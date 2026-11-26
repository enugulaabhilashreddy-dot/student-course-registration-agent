"""Nodes used by the multi-turn student information collection graph."""

from __future__ import annotations

import re
from collections.abc import Callable

from langchain_core.messages import AIMessage, HumanMessage

from app.agent.extraction import extract_student_information
from app.agent.state import (
    STUDENT_FIELDS,
    StudentRegistrationState,
    apply_student_updates,
    student_details_fingerprint,
)
from app.agent.routing import classify_confirmation_message
from app.observability.langfuse import observation, safe_update
from app.schemas.student import StudentInformation, StudentRegistrationDetails
from app.schemas.tool_results import EligibilityResult, RegistrationResult
from app.tools.eligibility_tools import check_course_eligibility
from app.tools.registration_tools import register_student

StudentExtractor = Callable[[str], StudentInformation]


def extract_and_merge_fields(
    state: StudentRegistrationState,
    extractor: StudentExtractor = extract_student_information,
) -> dict[str, object]:
    """Extract fields from the latest user message and merge non-missing values."""
    latest_user_message = next(
        (message for message in reversed(state.get("messages", [])) if isinstance(message, HumanMessage)),
        None,
    )
    if latest_user_message is None:
        return _invalidate_results("No user message was provided for extraction.")

    message_text = _message_text(latest_user_message)
    try:
        updates = _pending_field_update(message_text, state)
        if updates is None:
            updates = extractor(message_text)
        validated_updates = (
            updates if isinstance(updates, StudentInformation)
            else StudentInformation.model_validate(updates)
        )
        if _is_field_correction(message_text) and not any(
            getattr(validated_updates, field_name, None) is not None for field_name in STUDENT_FIELDS
        ):
            return _invalidate_results("A registration correction could not be validated.")
        merged = apply_student_updates(state, validated_updates)
        merged["validation_errors"] = []
    except Exception as error:
        return _invalidate_results(f"Could not process the latest message: {error}")

    return {
        field_name: merged.get(field_name)
        for field_name in STUDENT_FIELDS
    } | {
        "eligibility_result": merged.get("eligibility_result"),
        "validation_errors": merged.get("validation_errors", []),
        "confirmation_status": merged.get("confirmation_status", "not_requested"),
        "confirmation_fingerprint": merged.get("confirmation_fingerprint"),
    }


def _pending_field_update(message: str, state: StudentRegistrationState) -> StudentInformation | None:
    """Resolve obvious answers from the currently requested registration field."""
    missing = state.get("missing_fields", [])
    if not missing and state.get("confirmation_status") != "pending":
        return None
    text = message.strip()
    if missing and missing[0] == "student_id":
        match = re.fullmatch(
            r"(?:it is |it's |student id (?:is )?|id (?:is )?)?([a-z]*\d+[a-z0-9-]*)[.!]?",
            text,
            flags=re.IGNORECASE,
        )
        if match:
            return StudentInformation(student_id=match.group(1))
    if (missing and missing[0] == "score") or state.get("confirmation_status") == "pending":
        match = re.fullmatch(
            r"(?:my )?(?:score\s*(?:is|of|:)?\s*)?([-+]?\d+(?:\.\d+)?)\s*%?[.!]?",
            text,
            flags=re.IGNORECASE,
        )
        if match:
            raw = float(match.group(1))
            value: int | float = int(raw) if raw.is_integer() else raw
            return StudentInformation(score=value)
    return None


def _is_field_correction(message: str) -> bool:
    """Identify a correction statement that must not leave old approval active."""
    return bool(
        re.search(r"\b(actually|correct(?:ion)?|change|update|instead|replace|switch)\b", message.casefold())
        and re.search(r"\b(score|marks|grade|student id|id|name|course|c\d+)\b", message.casefold())
    )


def reject_invalid_input(state: StudentRegistrationState) -> dict[str, object]:
    """Reject an invalid score before any model or eligibility call."""
    latest_text = _latest_human_text(state) or ""
    registration_requested = bool(re.search(r"\b(register|enroll|enrol|apply)\b", latest_text.casefold()))
    missing_fields = list(state.get("missing_fields", []))
    if "score" in missing_fields:
        missing_fields.remove("score")
    missing_fields.insert(0, "score")
    return {
        "eligibility_result": None,
        "validation_errors": ["score must be a number between 0 and 100 inclusive"],
        "confirmation_status": "not_requested",
        "confirmation_fingerprint": None,
        "missing_fields": missing_fields,
        "registration_active": bool(state.get("registration_active") or registration_requested),
        "messages": [AIMessage(content="Please provide a valid score from 0 to 100 inclusive; rephrase or resend the corrected score.")],
    }


def reply_to_greeting(_state: StudentRegistrationState) -> dict[str, object]:
    """Reply to a greeting without changing registration or inquiry state."""
    return {"messages": [AIMessage(content="Hi! I can help with course information, eligibility, registration status, or registration.")]}


def identify_missing_fields(state: StudentRegistrationState) -> dict[str, object]:
    """Recalculate which required student fields remain unset."""
    missing_fields = [
        field_name for field_name in STUDENT_FIELDS if state.get(field_name) is None
    ]
    return {"missing_fields": missing_fields}


def ask_follow_up(state: StudentRegistrationState) -> dict[str, object]:
    """Append one focused question for the next missing field."""
    missing_fields = state.get("missing_fields", [])
    if not missing_fields:
        return {"messages": [AIMessage(content="I have all required details and can continue to validation.")]}

    prompts = {
        "student_name": "What is your full name?",
        "student_id": "What is your student ID?",
        "course_id": "Which course would you like to register for? Please provide its course ID.",
        "score": "What is your score as a percentage?",
    }
    next_field = missing_fields[0]
    return {"messages": [AIMessage(content=prompts[next_field])]}


def report_extraction_error(state: StudentRegistrationState) -> dict[str, object]:
    """Ask the user to rephrase after an extraction or validation failure."""
    errors = " ".join(state.get("validation_errors", [])).casefold()
    if "score must be a number between 0 and 100" in errors:
        message = "Please provide a valid score from 0 to 100 inclusive; rephrase or resend the corrected score."
    elif "correction could not be validated" in errors:
        message = "I couldn't validate that correction. Please restate the field and its new value; the previous confirmation has been cleared."
    else:
        message = (
            "I couldn't reliably extract details from that message. "
            "Please rephrase it or provide one registration detail at a time."
        )
    return {
        "messages": [
            AIMessage(content=message)
        ]
    }


def revalidate_eligibility(
    state: StudentRegistrationState,
    eligibility_checker: Callable[[str, int | float], dict[str, object]] = check_course_eligibility,
) -> dict[str, object]:
    """Check eligibility and request confirmation only when currently eligible."""
    if state.get("registration_status") == "registered":
        result = state.get("registration_result")
        suffix = f" Registration ID: {result.registration_id}." if result else ""
        return {
            "messages": [AIMessage(content="This conversation already has a completed registration." + suffix)]
        }

    try:
        details = StudentRegistrationDetails.model_validate(
            {field_name: state.get(field_name) for field_name in STUDENT_FIELDS}
        )
    except Exception as error:
        return {
            "eligibility_result": None,
            "validation_errors": [f"Registration details failed validation: {error}"],
            "confirmation_status": "not_requested",
            "confirmation_fingerprint": None,
            "messages": [AIMessage(content="Some registration details are invalid. Please correct them before I check eligibility.")],
        }

    try:
        with observation("tool.eligibility.check") as span:
            result = EligibilityResult.model_validate(
                eligibility_checker(details.course_id, details.score)
            )
            if span is not None:
                safe_update(span, output={"result_category": "eligible" if result.eligible else "not_eligible"})
    except Exception as error:
        return {
            "eligibility_result": None,
            "validation_errors": [f"Could not validate eligibility: {error}"],
            "confirmation_status": "not_requested",
            "confirmation_fingerprint": None,
            "messages": [AIMessage(content="I couldn't check eligibility just now. Please try again shortly.")],
        }

    if result.eligible:
        fingerprint = student_details_fingerprint(state)
        message = (
            "Your current details are eligible:\n"
            f"Name: {details.student_name}\n"
            f"Student ID: {details.student_id}\n"
            f"Course: {result.course_id}\n"
            f"Score: {result.score:g}% (minimum {result.minimum_score}%).\n"
            "Reply exactly 'CONFIRM REGISTRATION' to register, or 'CANCEL REGISTRATION' to decline."
        )
        confirmation_status = "pending"
    else:
        message = f"You are not currently eligible: {result.reason}"
        fingerprint = None
        confirmation_status = "not_requested"
    return {
        "eligibility_result": result,
        "validation_errors": [],
        "confirmation_status": confirmation_status,
        "confirmation_fingerprint": fingerprint,
        "messages": [AIMessage(content=message)],
    }


def decline_registration(state: StudentRegistrationState) -> dict[str, object]:
    """Record an explicit decline without calling the registration tool."""
    return {
        "confirmation_status": "declined",
        "confirmation_fingerprint": None,
        "registration_active": False,
        "messages": [AIMessage(content="Understood. I will not register you for this course.")],
    }


def confirm_and_register(
    state: StudentRegistrationState,
    eligibility_checker: Callable[[str, int | float], dict[str, object]] = check_course_eligibility,
    registrar: Callable[..., dict[str, object]] = register_student,
) -> dict[str, object]:
    """Enforce every registration gate before calling the registration tool."""
    latest_message = _latest_human_text(state)
    if latest_message is None or classify_confirmation_text(latest_message) != "confirm":
        return _confirmation_rejected("Please explicitly confirm the current details before registration.")
    if state.get("registration_status") == "registered":
        return {
            "confirmation_status": "confirmed",
            "registration_active": False,
            "messages": [AIMessage(content="This registration has already been completed.")],
        }
    if state.get("confirmation_status") != "pending":
        return _confirmation_rejected(
            "There is no pending confirmation for these details. Please review the current eligibility summary first."
        )
    if state.get("validation_errors") or state.get("missing_fields"):
        return _confirmation_rejected(
            "The current registration details are invalid or incomplete. Please correct them and review eligibility again."
        )

    try:
        details = StudentRegistrationDetails.model_validate(
            {field_name: state.get(field_name) for field_name in STUDENT_FIELDS}
        )
        current_fingerprint = student_details_fingerprint(state)
    except Exception as error:
        return _confirmation_rejected(f"Registration details are incomplete or invalid: {error}")

    if not state.get("confirmation_fingerprint") or current_fingerprint != state["confirmation_fingerprint"]:
        return _confirmation_rejected(
            "The confirmed details have changed. Eligibility and confirmation must be renewed."
        )
    stored_eligibility = state.get("eligibility_result")
    if (
        stored_eligibility is None
        or not stored_eligibility.eligible
        or stored_eligibility.course_id.casefold() != details.course_id.casefold()
        or stored_eligibility.score != details.score
    ):
        return _confirmation_rejected("Current eligibility has not been confirmed for these details.")

    try:
        with observation("tool.eligibility.check") as span:
            fresh_result = EligibilityResult.model_validate(
                eligibility_checker(details.course_id, details.score)
            )
            if span is not None:
                safe_update(
                    span,
                    output={
                        "result_category": "eligible" if fresh_result.eligible else "not_eligible"
                    }
                )
    except Exception as error:
        return {
            "eligibility_result": None,
            "confirmation_status": "not_requested",
            "confirmation_fingerprint": None,
            "validation_errors": [f"Could not recheck eligibility before registration: {error}"],
            "messages": [AIMessage(content="I couldn't recheck eligibility, so I did not register you. Please try again.")],
        }

    if (
        fresh_result.course_id.casefold() != details.course_id.casefold()
        or fresh_result.score != details.score
        or not fresh_result.eligible
    ):
        message = (
            f"Eligibility changed or no longer matches the confirmed details: {fresh_result.reason} "
            "I did not register you; please review the updated result."
        )
        return {
            "eligibility_result": fresh_result,
            "confirmation_status": "not_requested",
            "confirmation_fingerprint": None,
            "messages": [AIMessage(content=message)],
        }

    try:
        with observation("tool.registration.register") as span:
            registration = RegistrationResult.model_validate(
                registrar(
                    student_name=details.student_name,
                    student_id=details.student_id,
                    course_id=details.course_id,
                    score=details.score,
                )
            )
            if span is not None:
                safe_update(span, output={"result_category": "registered"})
    except Exception as error:
        return {
            "registration_status": "failed",
            "validation_errors": [f"Registration failed: {error}"],
            "messages": [AIMessage(content="Registration could not be completed. You can retry by confirming again.")],
        }

    return {
        "registration_status": "registered",
        "registration_result": registration,
        "confirmation_status": "confirmed",
        "confirmation_fingerprint": current_fingerprint,
        "registration_active": False,
        "validation_errors": [],
        "messages": [
            AIMessage(content=f"Registration successful. Your registration ID is {registration.registration_id}.")
        ],
    }


def _confirmation_rejected(message: str) -> dict[str, object]:
    """Return a safe response for a failed confirmation gate."""
    return {
        "confirmation_status": "not_requested",
        "confirmation_fingerprint": None,
        "messages": [AIMessage(content=message)],
    }


def _latest_human_text(state: StudentRegistrationState) -> str | None:
    """Find and extract text from the most recent human message."""
    latest = next(
        (message for message in reversed(state.get("messages", [])) if isinstance(message, HumanMessage)),
        None,
    )
    return _message_text(latest) if latest is not None else None


def classify_confirmation_text(message: str) -> str:
    """Classify the last human message as explicit confirmation or not."""
    return classify_confirmation_message(message)


def _invalidate_results(error: str) -> dict[str, object]:
    """Clear derived results when an incoming message cannot be validated."""
    return {
        "eligibility_result": None,
        "validation_errors": [error],
        "confirmation_status": "not_requested",
        "confirmation_fingerprint": None,
    }


def _message_text(message: HumanMessage) -> str:
    """Convert a human message's text content into the string accepted by extraction."""
    if isinstance(message.content, str):
        return message.content
    text_parts = [
        str(part["text"])
        for part in message.content
        if isinstance(part, dict) and part.get("type") == "text" and "text" in part
    ]
    return "\n".join(text_parts)
