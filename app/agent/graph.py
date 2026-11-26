"""LangGraph assembly and turn-by-turn entry point for information collection."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from functools import partial
from threading import Lock
from typing import cast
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
from app.tools.eligibility_tools import check_course_eligibility
from app.tools.course_tools import get_available_courses, load_courses
from app.tools.registration_tools import get_registration_status, register_student

_THREAD_LOCKS: dict[tuple[int, str], tuple[Lock, int]] = {}
_THREAD_LOCKS_GUARD = Lock()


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
    course_loader: CourseLoader = load_courses,
    available_courses_loader: AvailableCourseLoader = get_available_courses,
) -> CompiledStateGraph:
    """Build inquiry and registration flows with an in-memory saver by default."""
    builder = StateGraph(StudentRegistrationState)
    classifier = intent_classifier or partial(
        classify_message_intent,
        course_loader=course_loader,
    )

    builder.add_node("classify_intent", lambda state: classify_intent(state, classifier, course_loader))
    builder.add_node("prepare_registration", lambda state: prepare_registration(state, course_loader))
    builder.add_node(
        "extract_and_merge",
        lambda state: extract_and_merge_fields(state, extractor),
    )
    builder.add_node("identify_missing", identify_missing_fields)
    builder.add_node("ask_follow_up", ask_follow_up)
    builder.add_node(
        "revalidate_eligibility",
        lambda state: revalidate_eligibility(state, eligibility_checker),
    )
    builder.add_node("extraction_error", report_extraction_error)
    builder.add_node("decline_registration", decline_registration)
    builder.add_node("invalid_input", reject_invalid_input)
    builder.add_node("greeting", reply_to_greeting)
    builder.add_node(
        "answer_inquiries",
        lambda state: answer_inquiries(
            state,
            course_loader,
            available_courses_loader,
            eligibility_checker,
            status_checker,
        ),
    )
    builder.add_node("clarify_intent", clarify_intent)
    builder.add_node("intent_error", report_intent_error)
    builder.add_node(
        "confirm_and_register",
        lambda state: confirm_and_register(state, eligibility_checker, registrar),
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
            config = {"configurable": {"thread_id": normalized_thread_id}}
            snapshot = compiled_graph.get_state(config)
            if snapshot.values and "messages" in snapshot.values:
                # Only submit this turn's new message; the saver restores prior state.
                graph_input: StudentRegistrationState = {"messages": [human_message]}
            else:
                graph_input = create_initial_state()
                graph_input["messages"] = [human_message]
            result = compiled_graph.invoke(graph_input, config=config)
    else:
        current_state = create_initial_state() if state is None else StudentRegistrationState(state)
        current_state["messages"] = [*current_state.get("messages", []), human_message]
        # The legacy caller-managed path must not accidentally share a checkpoint.
        result = compiled_graph.invoke(
            current_state,
            config={"configurable": {"thread_id": f"one-shot-{uuid4().hex}"}},
        )

    return cast(StudentRegistrationState, result)
