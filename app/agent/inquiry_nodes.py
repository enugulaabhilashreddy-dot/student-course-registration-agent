"""Multi-action inquiry nodes backed by the existing course and registration tools."""

from __future__ import annotations

import re
from collections.abc import Callable

from langchain_core.messages import AIMessage, HumanMessage

from app.agent.intent_classifier import CourseLoader, IntentClassifier
from app.agent.state import StudentRegistrationState, apply_student_updates
from app.observability.langfuse import observation, safe_update
from app.schemas.intents import IntentAction, MessageAnalysis
from app.schemas.student import StudentInformation
from app.schemas.tool_results import EligibilityResult, RegistrationStatusResult
from app.storage.json_storage import JsonStorageError
from app.tools.course_tools import (
    CourseDataError,
    CourseRecord,
    find_course_references_in_text,
    get_available_courses,
    load_courses,
    resolve_course_reference,
)
from app.tools.eligibility_tools import check_course_eligibility
from app.tools.registration_tools import RegistrationError, get_registration_status

EligibilityChecker = Callable[[str, int | float], dict[str, object]]
RegistrationStatusChecker = Callable[[str, str], dict[str, object]]
IdentityVerifier = Callable[[str, StudentRegistrationState], bool]
AvailableCourseLoader = Callable[[], list[CourseRecord]]


def classify_intent(
    state: StudentRegistrationState,
    classifier: IntentClassifier,
    course_loader: CourseLoader = load_courses,
) -> dict[str, object]:
    """Classify the latest turn without modifying collected registration fields."""
    latest = _latest_human_message(state)
    if latest is None:
        return {"intent_error": "No user message was available for classification."}
    text = _message_text(latest)
    normalized = " ".join(re.findall(r"[a-z0-9]+", text.casefold()))
    if state.get("registration_status") == "registered" and _is_completed_registration_correction(text):
        analysis = MessageAnalysis(actions=[IntentAction(
            kind="clarification", course_references=[], list_scope=None,
            student_id=None, score=None,
        )], ambiguous=False)
        return {"current_intent": analysis.model_dump(), "intent_error": None}
    if re.search(r"\b(summarize|summarise|summary)\b", normalized) and re.search(
        r"\b(conversation|chat|discussion|previous|earlier|our)\b", normalized
    ):
        analysis = MessageAnalysis(actions=[IntentAction(
            kind="conversation_summary", course_references=[], list_scope=None,
            student_id=None, score=None,
        )], ambiguous=False)
        return {"current_intent": analysis.model_dump(), "intent_error": None}
    if re.fullmatch(r"(hi|hello|hey)( there)?|good morning|good afternoon|good evening", normalized):
        analysis = MessageAnalysis(actions=[IntentAction(
            kind="greeting", course_references=[], list_scope=None,
            student_id=None, score=None,
        )], ambiguous=False)
        return {"current_intent": analysis.model_dump(), "intent_error": None}
    if state.get("registration_active") and _is_registration_answer(text, state):
        analysis = MessageAnalysis(actions=[IntentAction(
            kind="registration", course_references=[], list_scope=None,
            student_id=None, score=None,
        )], ambiguous=False)
        return {"current_intent": analysis.model_dump(), "intent_error": None}

    if state.get("active_inquiry") == "personal_eligibility":
        try:
            with observation("tool.course_catalogue.load") as span:
                courses = course_loader()
                if span is not None:
                    safe_update(span, output={"result_category": "loaded", "item_count": len(courses)})
        except Exception:
            courses = []
        mentioned = find_course_references_in_text(text, courses)
        refs = [course["course_id"] for course in mentioned]
        score_match = re.search(r"\b(?:score|marks|grade)?\s*(?:is|of|:)?\s*(\d+(?:\.\d+)?)\s*%", text, re.IGNORECASE)
        if score_match is None:
            score_match = re.search(r"\b(?:score|marks|grade)\s+(\d+(?:\.\d+)?)\b", text, re.IGNORECASE)
        score = float(score_match.group(1)) if score_match else None
        if score is not None and score.is_integer():
            score = int(score)
        affirmation = bool(re.fullmatch(
            r"\s*(?:(?:yes|yeah|yep)\s+)?(correct|that one|that only|the first one)\s*[.!]?\s*|\s*(yes|yeah|yep)\s*[.!]?\s*",
            normalized,
        ))
        explicit_new_request = bool(re.search(
            r"\b(tell me|describe|details|minimum score|course information|list courses|show courses|register|registration status|summari[sz]e)\b",
            normalized,
        ))
        if not explicit_new_request and (refs or score is not None or affirmation):
            action = IntentAction(
                kind="personal_eligibility",
                course_references=refs,
                list_scope=None,
                student_id=None,
                score=score,
            )
            analysis = MessageAnalysis(actions=[action], ambiguous=False)
            return {"current_intent": analysis.model_dump(), "intent_error": None}
    try:
        analysis = MessageAnalysis.model_validate(classifier(text, state))
    except Exception as error:
        return {"intent_error": f"Message analysis failed: {error}"}
    summary_request = bool(
        re.search(r"\b(summarize|summarise|summary)\b", normalized)
        and re.search(r"\b(conversation|chat|discussion|previous|earlier|our)\b", normalized)
    )
    if not summary_request and any(item.kind == "conversation_summary" for item in analysis.actions):
        remaining = [item for item in analysis.actions if item.kind != "conversation_summary"]
        if not remaining:
            remaining = [IntentAction(
                kind="clarification", course_references=[], list_scope=None,
                student_id=None, score=None,
            )]
        analysis = MessageAnalysis(actions=remaining, ambiguous=analysis.ambiguous)
    return {"current_intent": analysis.model_dump(), "intent_error": None}


def _is_registration_answer(message: str, state: StudentRegistrationState) -> bool:
    """Recognize a pending-field answer or explicit correction without model routing."""
    text = " ".join(message.casefold().split())
    if re.search(r"\b(what is|tell me|describe|minimum score|course information|list courses|show courses|compare|availability|summari[sz]e|hi|hello|hey)\b", text):
        return False
    missing = state.get("missing_fields", [])
    if missing:
        field = missing[0]
        if field == "student_id" and re.fullmatch(
            r"(?:it is |it's |student id (?:is )?|id (?:is )?)?(?:[a-z]*\d+[a-z0-9-]*)[.!]?", text
        ):
            return True
        if field == "score" and re.fullmatch(
            r"(?:my )?(?:score\s*(?:is|of|:)?\s*)?[-+]?\d+(?:\.\d+)?\s*%?[.!]?", text
        ):
            return True
        if field in {"student_name", "course_id"} and len(text.split()) <= 5:
            return True
    correction = re.search(r"\b(actually|meant|correct(?:ion)?|change|update|instead|replace|switch)\b", text)
    field_signal = re.search(r"\b(score|marks|grade|student id|id|name|course|c\d+)\b", text)
    if correction and (field_signal or state.get("confirmation_status") == "pending"):
        return True
    return bool(
        state.get("confirmation_status") == "pending"
        and re.fullmatch(r"[-+]?\d+(?:\.\d+)?\s*%?[.!]?", text)
    )


def prepare_registration(
    state: StudentRegistrationState,
    course_loader: CourseLoader = load_courses,
) -> dict[str, object]:
    """Start or continue registration, resolving a safe course alias if provided."""
    updates: dict[str, object] = {
        "registration_active": True,
        "active_inquiry": None,
        "inquiry_course_ids": [],
        "inquiry_score": None,
        "inquiry_student_id": None,
        "inquiry_missing_fields": [],
        "eligibility_inquiry_results": [],
        "registration_lookup_results": [],
        "intent_error": None,
        "inquiry_errors": [],
    }
    action = next(
        (item for item in _analysis(state).actions if item.kind == "registration"),
        None,
    )
    latest = _latest_human_message(state)
    if action is None or latest is None or not action.course_references:
        return updates

    try:
        with observation("tool.course_catalogue.load") as span:
            courses = course_loader()
            if span is not None:
                safe_update(span, output={"result_category": "loaded", "item_count": len(courses)})
    except Exception:
        # Registration's own validation will return the catalogue error; do not
        # guess a course while preparing the current workflow.
        return updates

    candidates: dict[str, CourseRecord] = {}
    for reference in action.course_references:
        matches = resolve_course_reference(reference, courses)
        explicit_matches = find_course_references_in_text(_message_text(latest), courses)
        explicit_ids = {course["course_id"].casefold() for course in explicit_matches}
        for course in matches:
            if course["course_id"].casefold() in explicit_ids:
                candidates[course["course_id"].casefold()] = course

    if len(candidates) == 1:
        course = next(iter(candidates.values()))
        updated = apply_student_updates(state, {"course_id": course["course_id"]})
        updates["course_id"] = updated.get("course_id")
        updates["eligibility_result"] = updated.get("eligibility_result")
        updates["confirmation_status"] = updated.get("confirmation_status", "not_requested")
        updates["confirmation_fingerprint"] = updated.get("confirmation_fingerprint")
    return updates


def answer_inquiries(
    state: StudentRegistrationState,
    course_loader: CourseLoader = load_courses,
    available_course_loader: AvailableCourseLoader = get_available_courses,
    eligibility_checker: EligibilityChecker = check_course_eligibility,
    status_checker: RegistrationStatusChecker = get_registration_status,
    identity_verifier: IdentityVerifier = lambda _student_id, _state: False,
) -> dict[str, object]:
    """Execute requested read-only actions using canonical tool results only."""
    latest = _latest_human_message(state)
    if latest is None:
        return _inquiry_error("No user message was available.")
    if (
        state.get("registration_status") == "registered"
        and _is_completed_registration_correction(_message_text(latest))
    ):
        return {
            "messages": [AIMessage(content=(
                "That registration is already complete and cannot be changed in this chat. "
                "I have not changed the stored registration. Please contact the registrar "
                "to request a correction."
            ))],
            "intent_error": None,
        }

    analysis = _analysis(state)
    if any(action.kind == "greeting" for action in analysis.actions):
        return {"messages": [AIMessage(content="Hi! I can help with course information, eligibility, registration status, or registration.")]}
    if any(action.kind == "conversation_summary" for action in analysis.actions):
        prior = [message for message in state.get("messages", []) if message is not latest]
        lines = []
        for item in prior:
            if isinstance(item, HumanMessage):
                lines.append(f"You: {_message_text(item)}")
            elif isinstance(item, AIMessage):
                lines.append(f"Assistant: {_message_text(item)}")
        reply = (
            "Here is a summary of our conversation so far: " + " ".join(lines[-12:])
            if lines else "We have not discussed anything before this message yet."
        )
        return {"messages": [AIMessage(content=reply)], "inquiry_errors": [], "intent_error": None}

    try:
        with observation("tool.course_catalogue.load") as span:
            courses = course_loader()
            if span is not None:
                safe_update(span, output={"result_category": "loaded", "item_count": len(courses)})
    except (CourseDataError, JsonStorageError):
        return _inquiry_error("I could not read the course catalogue.")

    message_text = _message_text(latest)
    replies: list[str] = []
    updates: dict[str, object] = {"inquiry_errors": [], "intent_error": None}
    eligibility_results: list[EligibilityResult] = []
    status_results: list[RegistrationStatusResult] = []
    eligibility_score = state.get("inquiry_score")
    status_student_id = state.get("inquiry_student_id")
    pending_inquiry: str | None = None
    last_inquired_ids = list(state.get("last_inquired_course_ids", []))

    has_registration_action = any(action.kind == "registration" for action in analysis.actions)
    for action in analysis.actions:
        if action.kind == "registration":
            continue
        if action.kind == "clarification":
            replies.append(_focused_clarification(action, analysis.ambiguous))
            continue

        if action.kind in {"course_list", "course_count"}:
            scope = action.list_scope or ("available" if action.kind == "course_list" else "all")
            try:
                if scope == "available":
                    with observation("tool.course_catalogue.available") as span:
                        rows = available_course_loader()
                        if span is not None:
                            safe_update(span, output={"result_category": "loaded", "item_count": len(rows)})
                else:
                    rows = courses
            except Exception:
                replies.append("I could not retrieve the course list just now. Please try again.")
                continue
            if action.kind == "course_count":
                label = "available course" if scope == "available" else "course"
                replies.append(f"There {'is' if len(rows) == 1 else 'are'} {len(rows)} {label}{'' if len(rows) == 1 else 's'} in the catalogue.")
            elif not rows:
                replies.append(f"There are no {scope} courses in the catalogue.")
            else:
                rendered = "; ".join(
                    f"{course['course_id']} — {course['course_name']} "
                    f"(minimum score {course['minimum_score']}%, "
                    f"{'available' if course['available'] else 'not available'})"
                    for course in rows
                )
                replies.append(f"{'Available' if scope == 'available' else 'All'} courses: {rendered}.")
            continue

        resolved, unknown, ambiguous = _resolve_action_courses(action, message_text, courses)
        if not resolved and not unknown and not action.course_references:
            resolved = _contextual_courses(action, message_text, state, courses)
        if (
            not resolved
            and not action.course_references
            and action.kind in {"minimum_score", "availability", "course_comparison"}
            and re.search(r"\b(all|every|courses)\b", message_text.casefold())
        ):
            resolved = list(courses)
        for course in resolved:
            if course["course_id"] not in last_inquired_ids:
                last_inquired_ids.append(course["course_id"])
        if ambiguous:
            options = "; ".join(
                (
                    f"{reference} could refer to "
                    + ", ".join(f"{course['course_name']} ({course['course_id']})" for course in matches)
                    if matches
                    else f"I could not verify the course reference {reference!r} in your message"
                )
                for reference, matches in ambiguous.items()
            )
            replies.append(f"Which course do you mean? {options}.")
            continue

        if action.kind == "course_comparison":
            if unknown:
                replies.append("I could not find " + ", ".join(unknown) + " in the course catalogue.")
            if len(resolved) < 2:
                replies.append("Which two or more courses would you like me to compare? Please give their names, IDs, or aliases.")
                continue
            details = "; ".join(
                f"{course['course_name']} ({course['course_id']}): minimum score "
                f"{course['minimum_score']}%, {'available' if course['available'] else 'not available'}"
                for course in resolved
            )
            replies.append(f"Catalogue comparison: {details}.")
            continue

        if action.kind in {"course_details", "minimum_score", "availability"}:
            if not resolved:
                if unknown:
                    replies.append("I could not find " + ", ".join(unknown) + " in the course catalogue.")
                    continue
                replies.append("Which course would you like to know about? Please provide its name, ID, or alias.")
                continue
            for course in resolved:
                replies.append(_render_course_fact(action.kind, course))
            if unknown:
                replies.append("I could not find " + ", ".join(unknown) + " in the course catalogue.")
            continue

        if action.kind == "personal_eligibility":
            score = action.score if action.score is not None else eligibility_score
            course_ids = [course["course_id"] for course in resolved] + unknown
            if not course_ids and state.get("active_inquiry") == "personal_eligibility":
                course_ids = list(state.get("inquiry_course_ids", []))
            missing_values: list[str] = []
            if not course_ids:
                missing_values.append("course ID")
            if score is None:
                missing_values.append("score as a percentage")
            if missing_values:
                pending_inquiry = "personal_eligibility"
                updates.update(
                    {
                        "active_inquiry": pending_inquiry,
                        "inquiry_course_ids": course_ids,
                        "inquiry_score": score,
                        "inquiry_missing_fields": missing_values,
                        "eligibility_inquiry_results": [],
                    }
                )
                replies.append("To check personal eligibility, please provide the " + " and ".join(missing_values) + ".")
                continue

            try:
                StudentInformation.model_validate({"score": score})
            except Exception:
                replies.append("A score must be between 0 and 100. Please provide a valid percentage.")
                updates.update(
                    {
                        "active_inquiry": "personal_eligibility",
                        "inquiry_course_ids": course_ids,
                        "inquiry_score": None,
                        "inquiry_missing_fields": ["score"],
                        "eligibility_inquiry_results": [],
                    }
                )
                continue

            for course_id in course_ids:
                try:
                    with observation("tool.eligibility.check") as span:
                        result = EligibilityResult.model_validate(eligibility_checker(course_id, score))
                        if span is not None:
                            safe_update(
                                span,
                                output={
                                    "result_category": "eligible" if result.eligible else "not_eligible"
                                }
                            )
                    eligibility_results.append(result)
                    replies.append(
                        f"For {result.course_id} with a score of {result.score:g}%, you are "
                        f"{'eligible' if result.eligible else 'not eligible'}. {result.reason}"
                    )
                except Exception:
                    replies.append(f"I could not check eligibility for {course_id} just now. Please try again.")
            updates.update(
                {
                    "active_inquiry": None,
                    "inquiry_course_ids": course_ids,
                    "inquiry_score": score,
                    "inquiry_missing_fields": [],
                    "eligibility_inquiry_results": eligibility_results,
                }
            )
            continue

        if action.kind == "registration_status":
            student_id = action.student_id or status_student_id
            if student_id:
                try:
                    verified = identity_verifier(student_id, state)
                except Exception:
                    verified = False
                if not verified:
                    replies.append(
                        "I can't verify identity for registration lookups in this chat. "
                        "Please use an approved student verification channel."
                    )
                    updates.update({
                        "active_inquiry": None,
                        "inquiry_student_id": None,
                        "inquiry_course_ids": [],
                        "inquiry_missing_fields": [],
                        "registration_lookup_results": [],
                    })
                    continue
            course_ids = [course["course_id"] for course in resolved] + unknown
            if not course_ids and state.get("active_inquiry") == "registration_status":
                course_ids = list(state.get("inquiry_course_ids", []))
            missing = []
            if not student_id:
                missing.append("student ID")
            if not course_ids:
                missing.append("course ID")
            if missing:
                pending_inquiry = "registration_status"
                updates.update(
                    {
                        "active_inquiry": pending_inquiry,
                        "inquiry_student_id": student_id,
                        "inquiry_course_ids": course_ids,
                        "inquiry_missing_fields": missing,
                        "registration_lookup_results": [],
                    }
                )
                replies.append("To check a stored registration, please provide the " + " and ".join(missing) + ".")
                continue

            for course_id in course_ids:
                try:
                    with observation("tool.registration.status") as span:
                        result = RegistrationStatusResult.model_validate(status_checker(student_id, course_id))
                        if span is not None:
                            safe_update(
                                span,
                                output={
                                    "result_category": "record_found" if result.registered else "record_not_found"
                                }
                            )
                    status_results.append(result)
                    replies.append(
                        f"A registration record {'was found' if result.registered else 'was not found'} "
                        f"for student ID {result.student_id} and course {result.course_id}."
                    )
                except Exception:
                    replies.append("I could not check registration status just now. Please verify the IDs and try again.")
            updates.update(
                {
                    "active_inquiry": None,
                    "inquiry_student_id": student_id,
                    "inquiry_course_ids": course_ids,
                    "inquiry_missing_fields": [],
                    "registration_lookup_results": status_results,
                }
            )
            continue

    if pending_inquiry is None:
        # Clear a completed inquiry without touching registration eligibility.
        if any(action.kind in {"personal_eligibility", "registration_status"} for action in analysis.actions):
            updates.setdefault("active_inquiry", None)
            updates.setdefault("inquiry_missing_fields", [])

    if not replies:
        replies.append("What would you like to know about the courses or registration?")
    if analysis.ambiguous:
        replies.append("If you meant something else, please tell me which course or action you mean.")
    updates["messages"] = [AIMessage(content="\n\n".join(replies))]
    if last_inquired_ids:
        updates["last_inquired_course_ids"] = last_inquired_ids
    return updates


def clarify_intent(state: StudentRegistrationState) -> dict[str, object]:
    """Ask a focused action clarification without starting student collection."""
    latest = _latest_human_message(state)
    if (
        state.get("registration_status") == "registered"
        and latest is not None
        and _is_completed_registration_correction(_message_text(latest))
    ):
        prompt = (
            "That registration is already complete and cannot be changed in this chat. "
            "I have not changed the stored registration. Please contact the registrar "
            "to request a correction."
        )
    elif state.get("confirmation_status") == "pending":
        prompt = (
            "Your registration is still awaiting a decision. Say 'CONFIRM REGISTRATION' "
            "to proceed or 'CANCEL REGISTRATION' to decline."
        )
    else:
        prompt = "Would you like course information, an eligibility check, registration status, or a new registration?"
    return {"messages": [AIMessage(content=prompt)]}


def _is_completed_registration_correction(message: str) -> bool:
    """Identify attempted edits after completion without treating them as a new draft."""
    text = message.casefold()
    correction = re.search(r"\b(actually|wrong|incorrect|correct|change|update|replace|switch|meant)\b", text)
    target = re.search(r"\b(student\s*id|id|name|course|c\d{3,})\b", text)
    return bool(correction and target)


def report_intent_error(state: StudentRegistrationState) -> dict[str, object]:
    """Report classifier failure without falling through to registration collection."""
    return {
        "intent_error": state.get("intent_error"),
        "messages": [
            AIMessage(
                content=(
                    "I could not determine what you need. Please ask about a course, "
                    "eligibility, registration status, or starting a registration."
                )
            )
        ],
    }


def _analysis(state: StudentRegistrationState) -> MessageAnalysis:
    """Validate the checkpoint-safe analysis mapping stored by the classifier node."""
    raw_analysis = state.get("current_intent")
    if raw_analysis is None:
        raise ValueError("No message analysis is available.")
    return MessageAnalysis.model_validate(raw_analysis)


def _resolve_action_courses(
    action: IntentAction,
    message: str,
    courses: list[CourseRecord],
) -> tuple[list[CourseRecord], list[str], dict[str, list[CourseRecord]]]:
    """Resolve an action's references and retain unknown/ambiguous values explicitly."""
    resolved: dict[str, CourseRecord] = {}
    unknown: list[str] = []
    ambiguous: dict[str, list[CourseRecord]] = {}
    direct_matches = {
        course["course_id"].casefold(): course
        for course in find_course_references_in_text(message, courses)
    }
    references = action.course_references
    if not references:
        if len(direct_matches) > 1 and action.kind not in {"course_comparison", "personal_eligibility", "registration_status"}:
            return list(direct_matches.values()), [], {}
        return list(direct_matches.values()), [], {}

    for reference in references:
        candidates = resolve_course_reference(reference, courses)
        if not candidates:
            if _reference_appears_in_text(reference, message):
                unknown.append(reference.strip())
            else:
                ambiguous[reference] = []
            continue
        mentioned_candidates = [
            course for course in candidates if course["course_id"].casefold() in direct_matches
        ]
        if not mentioned_candidates:
            if _reference_appears_in_text(reference, message):
                unknown.append(reference.strip())
            else:
                ambiguous[reference] = []
            continue
        candidates = mentioned_candidates
        if len(candidates) > 1:
            ambiguous[reference] = candidates
        else:
            course = candidates[0]
            resolved[course["course_id"].casefold()] = course

    return list(resolved.values()), list(dict.fromkeys(unknown)), ambiguous


def _contextual_courses(
    action: IntentAction,
    message: str,
    state: StudentRegistrationState,
    courses: list[CourseRecord],
) -> list[CourseRecord]:
    """Apply a prior course only to clearly anaphoric follow-up questions."""
    if action.kind in {"course_list", "course_count", "registration", "clarification"}:
        return []
    if not re.search(r"\b(it|that|there|those|the course|what about|its)\b", message.casefold()):
        return []
    course_ids = {value.casefold() for value in state.get("last_inquired_course_ids", [])}
    return [course for course in courses if course["course_id"].casefold() in course_ids]


def _reference_appears_in_text(reference: str, text: str) -> bool:
    """Check a model-extracted reference as a token sequence, not a substring."""
    haystack = re.findall(r"[a-z0-9]+", text.casefold())
    needle = re.findall(r"[a-z0-9]+", reference.casefold())
    if not needle:
        return False
    return any(
        haystack[index : index + len(needle)] == needle
        for index in range(len(haystack) - len(needle) + 1)
    )


def _render_course_fact(kind: str, course: CourseRecord) -> str:
    """Render only catalogue-backed values for one course."""
    available = "available" if course["available"] else "not currently available"
    if kind == "minimum_score":
        return (
            f"{course['course_name']} ({course['course_id']}) requires a minimum score of "
            f"{course['minimum_score']}%. It is {available}."
        )
    if kind == "availability":
        return f"{course['course_name']} ({course['course_id']}) is {available}."
    return (
        f"{course['course_name']} ({course['course_id']}): {course['description']} "
        f"Category: {course['category']}. Minimum score: {course['minimum_score']}%. "
        f"Availability: {available}."
    )


def _focused_clarification(action: IntentAction, ambiguous: bool) -> str:
    """Return a short clarification for an ambiguous operation."""
    if action.course_references:
        return "Which of these course references did you mean: " + ", ".join(action.course_references) + "?"
    if ambiguous:
        return "Could you clarify which course or action you mean?"
    return "Would you like course information, an eligibility check, registration status, or registration?"


def _inquiry_error(message: str) -> dict[str, object]:
    """Return a safe inquiry error without modifying registration values."""
    return {
        "inquiry_errors": [message],
        "messages": [AIMessage(content="I could not answer that inquiry from the available data.")],
    }


def _latest_human_message(state: StudentRegistrationState) -> HumanMessage | None:
    """Return the most recent human message from conversation history."""
    return next(
        (message for message in reversed(state.get("messages", [])) if isinstance(message, HumanMessage)),
        None,
    )


def _message_text(message: HumanMessage) -> str:
    """Extract message text accepted by the classifier and entity resolver."""
    if isinstance(message.content, str):
        return message.content
    return "\n".join(
        str(part["text"])
        for part in message.content
        if isinstance(part, dict) and part.get("type") == "text" and "text" in part
    )
