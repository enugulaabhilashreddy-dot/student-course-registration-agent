"""LangGraph assembly and turn-by-turn entry point for information collection."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from functools import partial
from threading import Lock
from typing import Any, cast
from uuid import uuid4

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.agent.extraction import extract_student_information
from app.agent.inquiry_nodes import (
    AvailableCourseLoader,
    CourseLoader,
    EligibilityChecker,
    IdentityVerifier,
    RegistrationStatusChecker,
    answer_inquiries,
    classify_intent,
    clarify_intent,
    prepare_registration,
    report_intent_error,
)
from app.agent.intent_classifier import IntentClassifier, classify_message_intent
from app.agent.nodes import (
    StudentExtractor,
    ask_follow_up,
    confirm_and_register,
    decline_registration,
    extract_and_merge_fields,
    reject_invalid_input,
    reply_to_greeting,
    identify_missing_fields,
    revalidate_eligibility,
    report_extraction_error,
)
from app.agent.routing import (
    route_after_extraction,
    route_after_inquiries,
    route_after_intent,
    route_after_missing_fields,
    route_initial_message,
)
from app.agent.state import StudentRegistrationState, create_initial_state
from app.observability.langfuse import (
    SafeGenerationCallback,
    observation,
    pseudonymous_session_id,
    safe_update,
    trace_turn,
)
from app.tools.eligibility_tools import check_course_eligibility
from app.tools.course_tools import get_available_courses, load_courses
from app.tools.registration_tools import get_registration_status, register_student

_THREAD_LOCKS: dict[tuple[int, str], tuple[Lock, int]] = {}
_THREAD_LOCKS_GUARD = Lock()


def _traced_node(name: str, node: Callable[[StudentRegistrationState], dict[str, object]]):
    """Wrap a node with safe state summaries and no conversation payloads."""
    def run(state: StudentRegistrationState) -> dict[str, object]:
        with observation(f"graph.node.{name}", metadata={"node": name}) as span:
            if span is not None:
                safe_update(span, input=_safe_node_input(state))
            update = node(state)
            if span is not None:
                safe_output = _safe_node_output(update)
                error_result = safe_output["result_category"] in {"handled_error", "registration_failed"}
                safe_update(
                    span,
                    output=safe_output,
                )
                if error_result:
                    safe_update(span, level="ERROR", status_message="node_handled_error")
            return update
    return run


_SAFE_REGISTRATION_STATUSES = {"not_started", "registered", "failed"}
_SAFE_CONFIRMATION_STATUSES = {"not_requested", "pending", "confirmed", "declined"}
_SAFE_INQUIRY_NAMES = {"personal_eligibility", "registration_status"}
_SAFE_ACTION_NAMES = {
    "course_list", "course_count", "course_details", "minimum_score", "availability",
    "course_comparison", "personal_eligibility", "registration_status", "registration",
    "conversation_summary", "greeting", "clarification",
}


def _safe_choice(value: object, allowed: set[str]) -> str:
    return value if isinstance(value, str) and value in allowed else "unknown"


def _safe_node_input(state: StudentRegistrationState) -> dict[str, object]:
    """Summarize workflow state without serializing student or message fields."""
    missing_fields = state.get("missing_fields", [])
    return {
        "registration_status": _safe_choice(state.get("registration_status"), _SAFE_REGISTRATION_STATUSES),
        "confirmation_status": _safe_choice(state.get("confirmation_status"), _SAFE_CONFIRMATION_STATUSES),
        "active_inquiry": _safe_choice(state.get("active_inquiry"), _SAFE_INQUIRY_NAMES)
        if state.get("active_inquiry") is not None else "none",
        "registration_active": bool(state.get("registration_active")),
        "missing_field_count": len(missing_fields) if isinstance(missing_fields, list) else 0,
    }


def _safe_node_output(update: dict[str, object]) -> dict[str, object]:
    """Project a node update onto fixed categories and non-sensitive counts."""
    registration_status = _safe_choice(update.get("registration_status"), _SAFE_REGISTRATION_STATUSES)
    confirmation_status = _safe_choice(update.get("confirmation_status"), _SAFE_CONFIRMATION_STATUSES)
    missing_fields = update.get("missing_fields")
    errors = any(
        bool(update.get(key))
        for key in ("intent_error", "validation_errors", "inquiry_errors")
    )
    category = "handled_error" if errors else "updated"
    if registration_status == "registered":
        category = "registered"
    elif registration_status == "failed":
        category = "registration_failed"
    elif confirmation_status == "pending":
        category = "awaiting_confirmation"
    elif confirmation_status == "declined":
        category = "declined"
    elif isinstance(missing_fields, list):
        category = "awaiting_details" if missing_fields else "details_complete"
    elif update.get("messages"):
        category = "replied"

    eligibility = update.get("eligibility_result")
    eligible = getattr(eligibility, "eligible", None)
    if isinstance(eligible, bool):
        category = "eligible" if eligible else "not_eligible"

    current_intent = update.get("current_intent")
    action_categories: list[str] = []
    if isinstance(current_intent, dict):
        actions = current_intent.get("actions", [])
        if isinstance(actions, list):
            action_categories = sorted({
                action["kind"]
                for action in actions
                if isinstance(action, dict)
                and isinstance(action.get("kind"), str)
                and action["kind"] in _SAFE_ACTION_NAMES
            })
            if action_categories:
                category = "intent_classified"

    return {
        "result_category": category,
        "registration_status": registration_status,
        "confirmation_status": confirmation_status,
        "missing_field_count": len(missing_fields) if isinstance(missing_fields, list) else 0,
        "has_reply": bool(update.get("messages")),
        "action_categories": action_categories,
    }


@contextmanager
def _serialize_thread_turn(graph: CompiledStateGraph, thread_id: str):
    """Serialize checkpointer read/modify/write cycles for one graph thread."""
    key = (id(graph), thread_id)
    with _THREAD_LOCKS_GUARD:
        entry = _THREAD_LOCKS.get(key)
        lock, users = entry if entry is not None else (Lock(), 0)
        _THREAD_LOCKS[key] = (lock, users + 1)
    lock.acquire()
    try:
        yield
    finally:
        lock.release()
        with _THREAD_LOCKS_GUARD:
            current_lock, users = _THREAD_LOCKS[key]
            if users == 1:
                del _THREAD_LOCKS[key]
            else:
                _THREAD_LOCKS[key] = (current_lock, users - 1)


def build_collection_graph(
    extractor: StudentExtractor = extract_student_information,
    eligibility_checker: Callable[[str, int | float], dict[str, object]] = check_course_eligibility,
    registrar: Callable[..., dict[str, object]] = register_student,
    checkpointer: BaseCheckpointSaver | None = None,
    intent_classifier: IntentClassifier | None = None,
    status_checker: RegistrationStatusChecker = get_registration_status,
    identity_verifier: IdentityVerifier = lambda _student_id, _state: False,
    course_loader: CourseLoader = load_courses,
    available_courses_loader: AvailableCourseLoader = get_available_courses,
) -> CompiledStateGraph:
    """Build inquiry and registration flows with an in-memory saver by default."""
    builder = StateGraph(StudentRegistrationState)
    classifier = intent_classifier or partial(
        classify_message_intent,
        course_loader=course_loader,
    )

    builder.add_node("classify_intent", _traced_node("classify_intent", lambda state: classify_intent(state, classifier, course_loader)))
    builder.add_node("prepare_registration", _traced_node("prepare_registration", lambda state: prepare_registration(state, course_loader)))
    builder.add_node(
        "extract_and_merge",
        _traced_node("extract_and_merge", lambda state: extract_and_merge_fields(state, extractor)),
    )
    builder.add_node("identify_missing", _traced_node("identify_missing", identify_missing_fields))
    builder.add_node("ask_follow_up", _traced_node("ask_follow_up", ask_follow_up))
    builder.add_node(
        "revalidate_eligibility",
        _traced_node("revalidate_eligibility", lambda state: revalidate_eligibility(state, eligibility_checker)),
    )
    builder.add_node("extraction_error", _traced_node("extraction_error", report_extraction_error))
    builder.add_node("decline_registration", _traced_node("decline_registration", decline_registration))
    builder.add_node("invalid_input", _traced_node("invalid_input", reject_invalid_input))
    builder.add_node("greeting", _traced_node("greeting", reply_to_greeting))
    builder.add_node(
        "answer_inquiries",
        _traced_node("answer_inquiries", lambda state: answer_inquiries(
            state,
            course_loader,
            available_courses_loader,
            eligibility_checker,
            status_checker,
            identity_verifier,
        )),
    )
    builder.add_node("clarify_intent", _traced_node("clarify_intent", clarify_intent))
    builder.add_node("intent_error", _traced_node("intent_error", report_intent_error))
    builder.add_node(
        "confirm_and_register",
        _traced_node("confirm_and_register", lambda state: confirm_and_register(state, eligibility_checker, registrar)),
    )

    builder.add_conditional_edges(
        START,
        route_initial_message,
        {
            "confirm": "confirm_and_register",
            "decline": "decline_registration",
            "invalid_input": "invalid_input",
            "greeting": "greeting",
            "continue": "classify_intent",
        },
    )
    builder.add_conditional_edges(
        "classify_intent",
        route_after_intent,
        {
            "prepare_registration": "prepare_registration",
            "answer_inquiries": "answer_inquiries",
            "clarify_intent": "clarify_intent",
            "intent_error": "intent_error",
        },
    )
    builder.add_conditional_edges(
        "answer_inquiries",
        route_after_inquiries,
        {
            "prepare_registration": "prepare_registration",
            "end": END,
        },
    )
    builder.add_edge("prepare_registration", "extract_and_merge")
    builder.add_conditional_edges(
        "extract_and_merge",
        route_after_extraction,
        {
            "extraction_error": "extraction_error",
            "identify_missing": "identify_missing",
        },
    )
    builder.add_conditional_edges(
        "identify_missing",
        route_after_missing_fields,
        {
            "ask_follow_up": "ask_follow_up",
            "revalidate_eligibility": "revalidate_eligibility",
        },
    )
    builder.add_edge("ask_follow_up", END)
    builder.add_edge("revalidate_eligibility", END)
    builder.add_edge("extraction_error", END)
    builder.add_edge("decline_registration", END)
    builder.add_edge("invalid_input", END)
    builder.add_edge("greeting", END)
    builder.add_edge("confirm_and_register", END)
    builder.add_edge("clarify_intent", END)
    builder.add_edge("intent_error", END)
    saver = checkpointer if checkpointer is not None else InMemorySaver()
    return builder.compile(checkpointer=saver)


def invoke_turn(
    message: str,
    state: StudentRegistrationState | None = None,
    graph: CompiledStateGraph | None = None,
    *,
    thread_id: str | None = None,
    observability: Any | None = None,
) -> StudentRegistrationState:
    """Run a conversation turn, optionally resuming it by stable thread ID.

    When ``thread_id`` is provided, the graph's checkpointer owns conversation
    state. The caller must reuse the same ID for each turn and should not pass a
    state snapshot. Without a thread ID, the legacy caller-managed state mode is
    retained.
    """
    if not isinstance(message, str) or not message.strip():
        raise ValueError("message must be a non-empty string.")

    compiled_graph = graph or build_collection_graph()
    human_message = HumanMessage(content=message.strip())

    if thread_id is not None:
        if not isinstance(thread_id, str) or not thread_id.strip():
            raise ValueError("thread_id must be a non-empty string.")
        if state is not None:
            raise ValueError("Do not pass state when invoking a checkpointed thread.")

        normalized_thread_id = thread_id.strip()
        with _serialize_thread_turn(compiled_graph, normalized_thread_id):
            config: dict[str, Any] = {"configurable": {"thread_id": normalized_thread_id}}
            callbacks = [SafeGenerationCallback(observability)] if observability is not None else []
            if callbacks:
                config["callbacks"] = callbacks
            snapshot = compiled_graph.get_state(config)
            if snapshot.values and "messages" in snapshot.values:
                # Only submit this turn's new message; the saver restores prior state.
                graph_input: StudentRegistrationState = {"messages": [human_message]}
            else:
                graph_input = create_initial_state()
                graph_input["messages"] = [human_message]
            if observability is not None:
                with trace_turn(observability, pseudonymous_session_id(normalized_thread_id)):
                    result = compiled_graph.invoke(graph_input, config=config)
            else:
                result = compiled_graph.invoke(graph_input, config=config)
    else:
        current_state = create_initial_state() if state is None else StudentRegistrationState(state)
        current_state["messages"] = [*current_state.get("messages", []), human_message]
        # The legacy caller-managed path must not accidentally share a checkpoint.
        one_shot_id = f"one-shot-{uuid4().hex}"
        config = {"configurable": {"thread_id": one_shot_id}}
        if observability is not None:
            config["callbacks"] = [SafeGenerationCallback(observability)]
            with trace_turn(observability, pseudonymous_session_id(one_shot_id)):
                result = compiled_graph.invoke(current_state, config=config)
        else:
            result = compiled_graph.invoke(current_state, config=config)

    return cast(StudentRegistrationState, result)
