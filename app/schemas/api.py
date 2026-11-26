"""Pydantic request and response models for the HTTP API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.student import StudentInformation
from app.schemas.tool_results import EligibilityResult, RegistrationResult


class ChatRequest(BaseModel):
    """A single user message addressed to one conversation thread."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    thread_id: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1)


class ChatResponse(BaseModel):
    """Agent reply and current registration progress after one chat turn."""

    model_config = ConfigDict(extra="forbid")

    thread_id: str
    reply: str
    student_information: StudentInformation
    missing_fields: list[str]
    eligibility_result: EligibilityResult | None
    confirmation_status: Literal["not_requested", "pending", "confirmed", "declined"]
    registration_status: Literal["not_started", "registered", "failed"]
    registration_result: RegistrationResult | None


class ConversationMessage(BaseModel):
    """A user or assistant message in a conversation transcript."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str


class ConversationResponse(BaseModel):
    """Public representation of the latest checkpointed conversation state."""

    model_config = ConfigDict(extra="forbid")

    thread_id: str
    messages: list[ConversationMessage]
    student_information: StudentInformation
    missing_fields: list[str]
    eligibility_result: EligibilityResult | None
    validation_errors: list[str]
    confirmation_status: Literal["not_requested", "pending", "confirmed", "declined"]
    registration_status: Literal["not_started", "registered", "failed"]
    registration_result: RegistrationResult | None


class HealthResponse(BaseModel):
    """Basic API process health response."""

    status: Literal["ok"]


class CourseSummary(BaseModel):
    """Public catalogue fields shown to prospective students."""

    model_config = ConfigDict(extra="forbid")

    course_id: str
    course_name: str
    category: str
    description: str
    minimum_score: int
    available: bool


class CourseListResponse(BaseModel):
    """Available courses returned by the course catalogue endpoint."""

    model_config = ConfigDict(extra="forbid")

    courses: list[CourseSummary]
