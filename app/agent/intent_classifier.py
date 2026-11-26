"""Structured multi-intent analysis using the configured chat model."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable

from app.agent.model_factory import create_chat_model, load_model_settings
from app.observability.langfuse import observation, safe_update
from app.agent.state import StudentRegistrationState
from app.schemas.intents import IntentAction, MessageAnalysis
from app.tools.course_tools import CourseRecord, find_course_references_in_text, load_courses

INTENT_SYSTEM_PROMPT = """Analyze the latest user message as one or more independent actions.
Allowed action kinds:
- course_list: list catalogue entries. Use list_scope='available' when the user
  asks what is available; use 'all' when they ask for the complete catalogue.
- course_count: count all or available catalogue entries.
- course_details: describe a named course from the catalogue.
- minimum_score: report catalogue eligibility requirements such as the minimum
  score. This is not a personal eligibility check.
- availability: report whether a named course is currently available.
- course_comparison: compare two or more named courses using catalogue facts.
- personal_eligibility: check whether an explicitly stated score qualifies for
  an explicitly referenced course.
- registration_status: check a stored student/course registration record.
- registration: explicitly start or continue a registration conversation.
- conversation_summary: summarize the conversation so far.
- greeting: respond briefly to a greeting.
- clarification: intent or an entity cannot be determined safely.

Return every distinct action requested in the same message. Do not collapse a
course requirement question into personal_eligibility. A general course
question must never become registration. Only use registration for an explicit
request to register/enrol/apply, or when the supplied context says registration
is already active. Bare student details without an active registration are
ambiguous. Extract only values explicitly stated. Course references must be
copied from the user's message (ID, full name, or configured alias); do not
invent or canonicalize an unmentioned course. If a course reference is
uncertain, use clarification. Course facts are not part of this output; tools
will read those from the supplied catalogue.
"""

IntentClassifier = Callable[[str, StudentRegistrationState], MessageAnalysis]
CourseLoader = Callable[[], list[CourseRecord]]


def _build_analysis_model(model: Any, method: str) -> Runnable[Any, MessageAnalysis]:
    """Bind the multi-action Pydantic schema with the configured output method."""
    options: dict[str, Any] = {"method": method}
    if method != "json_mode":
        options["strict"] = True
    return model.with_structured_output(MessageAnalysis, **options)


def classify_message_intent(
    message: str,
    state: StudentRegistrationState,
    structured_model: Runnable[Any, Any] | None = None,
    course_loader: CourseLoader = load_courses,
) -> MessageAnalysis:
    """Classify multiple requests and preserve explicit entity references.

    This function never generates course facts. Its output is validated and
    guarded against clear course or eligibility questions being routed to
    registration; inquiry nodes resolve all facts from the course tools.
    """
    if not isinstance(message, str) or not message.strip():
        raise ValueError("message must be a non-empty string.")

    with observation("tool.course_catalogue.load") as span:
        courses = course_loader()
        if span is not None:
            safe_update(span, output={"result_category": "loaded", "item_count": len(courses)})
    catalogue_context = "\n".join(
        " | ".join(
            [
                course["course_id"],
                course["course_name"],
                course["category"],
                f"aliases={', '.join(course.get('aliases', []))}",
                f"minimum_score={course['minimum_score']}",
                f"available={course['available']}",
                f"description={course['description']}",
            ]
        )
        for course in courses
    )
    active_context = (
        f"Registration active: {bool(state.get('registration_active'))}. "
        f"Pending inquiry: {state.get('active_inquiry') or 'none'}. "
        f"Previously discussed course IDs: {', '.join(state.get('last_inquired_course_ids', [])) or 'none'}."
    )

    if structured_model is None:
        settings = load_model_settings()
        structured_model = _build_analysis_model(
            create_chat_model(),
            settings.structured_output_method,
        )

    raw_result = structured_model.invoke(
        [
            SystemMessage(content=INTENT_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"{active_context}\n\nLive course catalogue for reference resolution only:\n"
                    f"{catalogue_context}\n\nLatest user message:\n{message.strip()}"
                )
            ),
        ]
    )
    if isinstance(raw_result, MessageAnalysis):
        analysis = raw_result
    else:
        if hasattr(raw_result, "model_dump"):
            raw_result = raw_result.model_dump()
        analysis = MessageAnalysis.model_validate(raw_result)
    return _protect_clear_requests(message.strip(), analysis, courses, state)


def _protect_clear_requests(
    message: str,
    analysis: MessageAnalysis,
    courses: list[CourseRecord],
    state: StudentRegistrationState,
) -> MessageAnalysis:
    """Apply deterministic safety rules to clear inquiry and registration cues."""
    text = " ".join(message.casefold().split())
    actions = list(analysis.actions)
    explicit_registration = bool(
        re.search(
            r"\b(register me|register for|start (?:a )?registration|enrol me|enroll me|"
            r"enrol in|enroll in|enrol for|enroll for|sign me up|sign up for|sign up in|"
            r"apply for|apply to)\b",
            text,
        )
    )
    active_registration = bool(state.get("registration_active"))
    explicit_courses = find_course_references_in_text(message, courses)
    references = [course["course_id"] for course in explicit_courses]
    references.extend(re.findall(r"\b[A-Z]{1,4}[- ]?\d{2,}\b", message, flags=re.IGNORECASE))
    references = list(dict.fromkeys(references))

    if re.search(r"\b(summarize|summarise|summary)\b", text) and re.search(
        r"\b(conversation|chat|discussion|previous|earlier|our)\b", text
    ):
        return MessageAnalysis(actions=[_action("conversation_summary", [])], ambiguous=False)

    if state.get("active_inquiry") == "personal_eligibility":
        # A pending eligibility question owns short follow-up turns. Treat course
        # names/IDs and score replies as answers to it, not fresh intents.
        pending_refs = references
        score = _extract_score_hint(message)
        if pending_refs or score is not None or re.fullmatch(
            r"\s*(yes|yeah|yep|correct|that one|that only|the first one)\s*[.!]?\s*", text
        ):
            return MessageAnalysis(
                actions=[_action("personal_eligibility", pending_refs, score=score)],
                ambiguous=False,
            )

    personal_eligibility = bool(
        re.search(
            r"\b(am i eligible|if i am eligible|check if i am eligible|"
            r"do i qualify|can i qualify|would i qualify|"
            r"is my score|does my score meet|can i get into|will i qualify|"
            r"eligibility check|check eligibility|check my eligibility)\b",
            text,
        )
    )
    requirements_question = bool(
        re.search(
            r"\b(minimum score|minimum|threshold|required score|eligibility requirements|"
            r"eligibility criteria|what score do i need|what score is needed|requirements)\b",
            text,
        )
    )
    course_list_question = bool(
        re.search(r"\b(list|show|offer|catalogue|catalog|courses first|give me the courses|course information|information about courses|all courses|available courses)\b", text)
        and re.search(r"\bcourses?\b", text)
    )
    count_question = bool(re.search(r"\b(how many|count|number of)\b", text) and re.search(r"\bcourses?\b", text))
    comparison_question = bool(re.search(r"\b(compare|comparison|difference between|versus|vs\.?)\b", text))
    availability_question = bool(re.search(r"\b(available|availability|open for enrollment)\b", text))
    detail_question = bool(
        re.search(r"\b(about|describe|description|details|explain|what is|tell me)\b", text)
        and (references or re.search(r"\bcourse\b", text))
    )

    # Keep status questions distinct from a new registration request.
    if re.search(r"\b(registration status|am i registered|did i register|have i registered)\b", text):
        actions = [action for action in actions if action.kind != "registration"]
        if not any(action.kind == "registration_status" for action in actions):
            actions.append(_action("registration_status", references, student_id=_extract_student_id_hint(message)))

    if personal_eligibility:
        actions = [
            action
            for action in actions
            if action.kind not in {"minimum_score", "clarification"}
            and (action.kind != "registration" or explicit_registration)
        ]
        if not any(action.kind == "personal_eligibility" for action in actions):
            actions.append(
                _action(
                    "personal_eligibility",
                    references,
                    score=_extract_score_hint(message),
                )
            )
    elif requirements_question and (references or "course" in text or "courses" in text):
        actions = [
            action
            for action in actions
            if action.kind != "personal_eligibility"
            and (action.kind != "registration" or explicit_registration)
        ]
        if not any(action.kind == "minimum_score" for action in actions):
            actions.append(_action("minimum_score", references))

    if course_list_question:
        actions = [action for action in actions if action.kind != "clarification"]
        if not explicit_registration:
            actions = [action for action in actions if action.kind != "registration"]
        if not any(action.kind == "course_list" for action in actions):
            actions.append(
                _action(
                    "course_list",
                    [],
                    list_scope="all" if re.search(r"\b(all|every|complete)\b", text) else "available",
                )
            )
    if count_question and not any(action.kind == "course_count" for action in actions):
        if not explicit_registration:
            actions = [action for action in actions if action.kind != "registration"]
        actions.append(
            _action(
                "course_count",
                [],
                list_scope="available" if "available" in text else "all",
            )
        )
    if comparison_question and references and not any(action.kind == "course_comparison" for action in actions):
        if not explicit_registration:
            actions = [action for action in actions if action.kind != "registration"]
        actions.append(_action("course_comparison", references))
    if availability_question and references and not any(action.kind == "availability" for action in actions):
        if not explicit_registration:
            actions = [action for action in actions if action.kind != "registration"]
        actions.append(_action("availability", references))
    if detail_question and references and not any(
        action.kind in {"course_details", "minimum_score", "availability"} for action in actions
    ):
        if not explicit_registration:
            actions = [action for action in actions if action.kind != "registration"]
        actions.append(_action("course_details", references))

    if not explicit_registration and not active_registration:
        # A model guess based on a name/score alone may not open collection.
        actions = [action for action in actions if action.kind != "registration"]
        if not actions:
            actions = [_action("clarification", [])]

    return MessageAnalysis(actions=actions, ambiguous=analysis.ambiguous)


def _action(
    kind: str,
    course_references: list[str],
    *,
    list_scope: str | None = None,
    student_id: str | None = None,
    score: int | float | None = None,
) -> IntentAction:
    """Construct an action with the complete strict-output field set."""
    return IntentAction(
        kind=kind,
        course_references=course_references,
        list_scope=list_scope,
        student_id=student_id,
        score=score,
    )


def _extract_student_id_hint(message: str) -> str | None:
    """Extract a conservative student ID token for status inquiries."""
    match = re.search(r"\b(?:student\s*id|id)\s*(?:is|:)?\s*([A-Z0-9-]{3,})\b", message, re.IGNORECASE)
    return match.group(1) if match else None


def _extract_score_hint(message: str) -> int | float | None:
    """Extract an explicitly labeled score, a score after 'with', or a percent."""
    match = re.search(
        r"\b(?:score|marks|grade)\s*(?:is|of|:)?\s*(\d+(?:\.\d+)?)\s*%?",
        message,
        re.IGNORECASE,
    )
    if match is None:
        match = re.search(r"\bwith\s+(\d+(?:\.\d+)?)\s*%?", message, re.IGNORECASE)
    if match is None:
        match = re.search(r"\b(\d+(?:\.\d+)?)\s*%", message)
    if match is None:
        return None
    value = float(match.group(1))
    return int(value) if value.is_integer() else value
