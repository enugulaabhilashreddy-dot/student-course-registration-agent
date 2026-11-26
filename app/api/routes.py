"""HTTP routes that adapt requests to the existing LangGraph workflow."""

from __future__ import annotations

import logging
from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Path, Request, status
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph.state import CompiledStateGraph

from app.agent.graph import invoke_turn
from app.agent.state import STUDENT_FIELDS, StudentRegistrationState
from app.schemas.api import (
    ChatRequest,
    ChatResponse,
    CourseSummary,
    CourseListResponse,
    ConversationMessage,
    ConversationResponse,
    HealthResponse,
)
from app.schemas.student import StudentInformation
from app.storage.json_storage import JsonStorageError
from app.tools.course_tools import CourseDataError, get_available_courses

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/courses", response_model=CourseListResponse)
def list_courses() -> CourseListResponse:
    """Return available courses from the existing JSON-backed course tool."""
    try:
        courses = get_available_courses()
        # CourseRecord also carries internal aliases for intent resolution.
        # Project the public fields explicitly to keep the API response schema
        # stable and avoid passing undeclared keys into strict Pydantic models.
        return CourseListResponse(
            courses=[
                CourseSummary(
                    course_id=course["course_id"],
                    course_name=course["course_name"],
                    category=course["category"],
                    description=course["description"],
                    minimum_score=course["minimum_score"],
                    available=course["available"],
                )
                for course in courses
            ]
        )
    except (CourseDataError, JsonStorageError) as error:
        logger.exception("Course catalogue could not be loaded")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The course catalogue is unavailable.",
        ) from error


@router.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    """Run one message through the shared graph and return its latest reply."""
    graph = _get_graph(request)
    try:
        state = invoke_turn(
            payload.message,
            graph=graph,
            thread_id=payload.thread_id,
            observability=getattr(request.app.state, "observability", None),
        )
        reply = _latest_assistant_text(state)
        return _chat_response(payload.thread_id, reply, state)
    except Exception as error:
        logger.exception("Chat request failed for thread %s", payload.thread_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="The agent could not process this request.",
        ) from error


@router.get("/conversation/{thread_id}", response_model=ConversationResponse)
def get_conversation(
    request: Request,
    thread_id: Annotated[str, Path(min_length=1, max_length=128)],
) -> ConversationResponse:
    """Read the public conversation view from the graph checkpointer."""
    normalized_thread_id = thread_id.strip()
    if not normalized_thread_id:
        raise HTTPException(status_code=422, detail="thread_id must not be blank.")

    graph = _get_graph(request)
    try:
        snapshot = graph.get_state({"configurable": {"thread_id": normalized_thread_id}})
    except Exception as error:
        logger.exception("Could not read conversation %s", normalized_thread_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="The conversation state could not be read.",
        ) from error

    state = snapshot.values
    if not state or not state.get("messages"):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")

    try:
        return _conversation_response(normalized_thread_id, state)
    except Exception as error:
        logger.exception("Could not format conversation %s", normalized_thread_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="The conversation state could not be read.",
        ) from error


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    """Report whether the application has initialized its graph."""
    if getattr(request.app.state, "graph", None) is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The agent graph is not available.",
        )
    return HealthResponse(status="ok")


def _get_graph(request: Request) -> CompiledStateGraph:
    """Return the graph initialized by the application lifespan."""
    graph = getattr(request.app.state, "graph", None)
    if graph is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The agent graph is not available.",
        )
    return graph


def _student_information(state: dict[str, Any]) -> StudentInformation:
    """Build the typed student information view from workflow fields."""
    return StudentInformation.model_validate(
        {field_name: state.get(field_name) for field_name in STUDENT_FIELDS}
    )


def _chat_response(thread_id: str, reply: str, state: StudentRegistrationState) -> ChatResponse:
    """Project internal graph state onto the stable chat response schema."""
    return ChatResponse(
        thread_id=thread_id,
        reply=reply,
        student_information=_student_information(state),
        missing_fields=state.get("missing_fields", []),
        eligibility_result=state.get("eligibility_result"),
        confirmation_status=state.get("confirmation_status", "not_requested"),
        registration_status=state.get("registration_status", "not_started"),
        registration_result=state.get("registration_result"),
    )


def _conversation_response(thread_id: str, state: dict[str, Any]) -> ConversationResponse:
    """Project a checkpoint snapshot onto the public conversation schema."""
    return ConversationResponse(
        thread_id=thread_id,
        messages=[
            ConversationMessage(role=role, content=content)
            for role, content in (_public_message(message) for message in state.get("messages", []))
            if role is not None
        ],
        student_information=_student_information(state),
        missing_fields=state.get("missing_fields", []),
        eligibility_result=state.get("eligibility_result"),
        validation_errors=state.get("validation_errors", []),
        confirmation_status=state.get("confirmation_status", "not_requested"),
        registration_status=state.get("registration_status", "not_started"),
        registration_result=state.get("registration_result"),
    )


def _public_message(message: Any) -> tuple[str | None, str]:
    """Convert a LangChain message to a simple API role and text pair."""
    if isinstance(message, HumanMessage):
        role = "user"
    elif isinstance(message, AIMessage):
        role = "assistant"
    else:
        return None, ""

    content = message.content
    if isinstance(content, str):
        return role, content
    text_parts = [
        str(part["text"])
        for part in content
        if isinstance(part, dict) and part.get("type") == "text" and "text" in part
    ]
    return role, "\n".join(text_parts)


def _latest_assistant_text(state: StudentRegistrationState) -> str:
    """Return the newest assistant reply as plain text."""
    for message in reversed(state.get("messages", [])):
        if isinstance(message, AIMessage):
            _, content = _public_message(message)
            return content
    raise RuntimeError("The workflow returned no assistant message.")
