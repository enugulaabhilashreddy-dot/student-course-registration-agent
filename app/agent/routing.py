"""Conditional routing for the student collection graph."""

from __future__ import annotations

import re
from typing import Literal

from langchain_core.messages import HumanMessage

from app.agent.state import StudentRegistrationState


def route_after_extraction(
    state: StudentRegistrationState,
) -> Literal["extraction_error", "identify_missing"]:
    """Route extraction failures to a recovery response."""
    if state.get("validation_errors"):
        return "extraction_error"
    return "identify_missing"


def route_after_missing_fields(
    state: StudentRegistrationState,
) -> Literal["ask_follow_up", "revalidate_eligibility"]:
    """Choose a follow-up question or revalidate complete details."""
    if state.get("missing_fields"):
        return "ask_follow_up"
    return "revalidate_eligibility"


def route_after_intent(
    state: StudentRegistrationState,
) -> Literal[
    "prepare_registration",
    "answer_inquiries",
    "clarify_intent",
    "intent_error",
]:
    """Route multi-action analysis while protecting registration confirmation."""
    if state.get("intent_error"):
        return "intent_error"

    analysis = state.get("current_intent")
    if not analysis:
        return "clarify_intent"
    actions = analysis.get("actions", [])
    kinds = {
        action.get("kind")
        for action in actions
        if isinstance(action, dict)
    }

    if state.get("registration_active") and _is_registration_follow_up(state):
        return "prepare_registration"

    if state.get("confirmation_status") == "pending" and kinds == {"clarification"}:
        return "clarify_intent"
    has_registration = "registration" in kinds
    has_inquiry = bool(kinds - {"registration"})
    if has_registration and has_inquiry:
        return "answer_inquiries"
    if has_registration:
        return "prepare_registration"
    if kinds - {"clarification"}:
        return "answer_inquiries"
    if state.get("registration_active"):
        return "prepare_registration"
    return "answer_inquiries"


def route_after_inquiries(state: StudentRegistrationState) -> Literal["prepare_registration", "end"]:
    """Continue registration only when the same message explicitly requested it."""
    analysis = state.get("current_intent") or {}
    actions = analysis.get("actions", [])
    if any(isinstance(action, dict) and action.get("kind") == "registration" for action in actions):
        return "prepare_registration"
    return "end"


def classify_confirmation_message(
    message: str,
) -> Literal["confirm", "decline", "continue"]:
    """Recognize clear natural-language decisions while rejecting vague replies."""
    normalized = " ".join(re.findall(r"[a-z0-9]+", message.casefold()))
    normalized = re.sub(r"\bdon t\b", "dont", normalized)
    confirmation_phrases = {
        "confirm",
        "confirm registration",
        "confirm my registration",
        "confirm the registration",
        "confirm these details",
        "confirm the details",
        "i confirm",
        "i confirm registration",
        "i confirm my registration",
        "i confirm these details",
        "i confirm the details",
        "yes confirm registration",
        "yes i confirm",
        "yes i confirm registration",
        "yes please register me",
        "please register me",
        "please proceed with registration",
        "proceed with registration",
        "go ahead and register me",
        "i agree to register",
        "i authorize registration",
    }
    decline_phrases = {
        "cancel registration",
        "cancel my registration",
        "please cancel registration",
        "please cancel my registration",
        "decline registration",
        "i decline",
        "i decline registration",
        "do not register",
        "dont register",
        "i do not want to register",
        "i dont want to register",
        "i do not wish to register",
        "i dont wish to register",
        "no please cancel",
        "no cancel registration",
        "no",
        "no thanks",
    }
    if normalized in confirmation_phrases:
        return "confirm"
    if normalized in decline_phrases:
        return "decline"
    if re.fullmatch(
        r"(?:yes )?(?:please )?i confirm (?:my |the |these |those )?registration(?: details?)?(?: are correct)?",
        normalized,
    ):
        return "confirm"
    if re.fullmatch(r"(?:please )?confirm (?:the )?registration(?: details)?", normalized):
        return "confirm"
    if re.fullmatch(r"(?:yes )?(?:please )?register me(?: for (?:the )?course)?", normalized):
        return "confirm"
    if re.fullmatch(
        r"(?:no )?(?:please )?(?:cancel|decline) (?:my |the )?registration",
        normalized,
    ):
        return "decline"
    if re.fullmatch(r"(?:no )?i (?:do not|dont) (?:want|wish) to register", normalized):
        return "decline"
    return "continue"


def route_initial_message(
    state: StudentRegistrationState,
) -> Literal["confirm", "decline", "invalid_input", "greeting", "continue"]:
    """Route explicit confirmation/decline before ordinary extraction runs."""
    latest_message = next(
        (message for message in reversed(state.get("messages", [])) if isinstance(message, HumanMessage)),
        None,
    )
    if latest_message is None or not isinstance(latest_message.content, str):
        return "continue"
    text = latest_message.content
    decision = classify_confirmation_message(text)
    if decision != "continue":
        return decision
    if _has_invalid_score(text, state):
        return "invalid_input"
    if re.fullmatch(r"\s*(hi|hello|hey)( there)?\s*[.!?]*\s*|\s*good (morning|afternoon|evening)\s*[.!?]*\s*", text.casefold()):
        return "greeting"
    return "continue"


def _has_invalid_score(message: str, state: StudentRegistrationState) -> bool:
    """Recognize invalid explicit or pending-field score answers before model calls."""
    text = message.casefold().strip()
    awaiting_score = state.get("registration_active") and bool(
        state.get("missing_fields") and state["missing_fields"][0] == "score"
    )
    pending_score = awaiting_score or (
        state.get("registration_active") and state.get("confirmation_status") == "pending"
    )
    if re.match(r"\s*(what|which|how|minimum|threshold|required)\b", text) and not re.search(
        r"\b(actually|correct|change|update|instead|my score|score is|score of)\b", text
    ):
        return False
    explicit_registration = bool(re.search(r"\b(register|enroll|enrol|apply)\b", text))
    score_label = re.search(
        r"\b(?:my )?(?:score|marks|grade)\s*(?:(?:is|of|to)\s*|:\s*)?([^\s,;!?]+)",
        text,
    )
    bare_score = re.fullmatch(r"\s*[-+]?(?:\d+(?:\.\d*)?|\.\d+)\s*%?\s*[.!]?\s*", text)
    score_claim = bool(score_label and (explicit_registration or state.get("registration_active")))
    invalid_pending_text = bool(awaiting_score and not score_label and not bare_score and len(text.split()) <= 4)
    if not (score_claim or (pending_score and bare_score) or invalid_pending_text):
        return False
    score_token = score_label.group(1).rstrip(".") if score_label else None
    if score_token is not None and not re.fullmatch(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)%?", score_token):
        return True
    candidate = score_token or (bare_score.group(0).strip(" .!%") if bare_score else None)
    if candidate is None:
        return True
    try:
        value = float(candidate.rstrip("%"))
    except ValueError:
        return True
    return not 0 <= value <= 100


def _is_registration_follow_up(state: StudentRegistrationState) -> bool:
    """Route short answers and explicit field corrections to collection first."""
    latest = next(
        (item for item in reversed(state.get("messages", [])) if isinstance(item, HumanMessage)),
        None,
    )
    if latest is None or not isinstance(latest.content, str):
        return False
    text = latest.content.strip().casefold()
    if re.search(r"\b(what is|tell me|describe|minimum score|course information|list courses|show courses|summari[sz]e|hi|hello|hey)\b", text):
        return False

    missing = state.get("missing_fields", [])
    if missing:
        next_field = missing[0]
        if next_field == "student_id" and re.fullmatch(
            r"(?:it is |it's |student id (?:is )?|id (?:is )?)?(?:[a-z]*\d+[a-z0-9-]*)[.!]?", text
        ):
            return True
        if next_field == "score" and re.fullmatch(r"(?:score\s*(?:is|of|:)?\s*)?[-+]?\d+(?:\.\d+)?\s*%?[.!]?", text):
            return True
        if next_field in {"student_name", "course_id"} and len(text.split()) <= 5:
            return True

    if state.get("confirmation_status") == "pending" and re.fullmatch(r"[-+]?\d+(?:\.\d+)?\s*%?[.!]?", text):
        return True

    correction = re.search(r"\b(actually|meant|correct(?:ion)?|change|update|instead|replace|switch)\b", text)
    if not correction:
        return False
    field_signal = re.search(
        r"\b(score|marks|grade|student id|id|name|course|for c\d+|c\d+)\b", text
    )
    if field_signal:
        return True
    return bool(
        state.get("confirmation_status") == "pending"
        and len(text.split()) <= 8
    )
