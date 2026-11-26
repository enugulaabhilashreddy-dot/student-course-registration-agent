"""Validated multi-action analysis for natural-language chat messages."""

from __future__ import annotations

from math import isfinite
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

ActionKind = Literal[
    "course_list",
    "course_count",
    "course_details",
    "minimum_score",
    "availability",
    "course_comparison",
    "personal_eligibility",
    "registration_status",
    "registration",
    "conversation_summary",
    "greeting",
    "clarification",
]
CourseScope = Literal["all", "available"]


class IntentAction(BaseModel):
    """One requested operation and the explicit values needed to perform it."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    kind: ActionKind
    course_references: list[str]
    list_scope: CourseScope | None
    student_id: str | None
    score: int | float | None

    @field_validator("course_references")
    @classmethod
    def validate_course_references(cls, values: list[str]) -> list[str]:
        """Reject blank or duplicate reference strings."""
        normalized: set[str] = set()
        for value in values:
            if not value.strip():
                raise ValueError("course references must not be blank")
            key = " ".join(value.casefold().split())
            if key in normalized:
                continue
            normalized.add(key)
        return [value.strip() for value in values]

    @field_validator("student_id", mode="before")
    @classmethod
    def validate_student_id(cls, value: object) -> object:
        """Allow an omitted ID but reject blank explicit IDs."""
        if value is None:
            return None
        if not isinstance(value, str) or not value.strip():
            raise ValueError("student_id must be a non-empty string when provided")
        return value.strip()

    @field_validator("score", mode="before")
    @classmethod
    def validate_score_type(cls, value: object) -> object:
        """Reject booleans and non-finite values while leaving range checks to tools."""
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("score must be numeric")
        if isinstance(value, float) and not isfinite(value):
            raise ValueError("score must be finite")
        return value


class MessageAnalysis(BaseModel):
    """One or more independently actionable intents found in a user message."""

    model_config = ConfigDict(extra="forbid")

    actions: list[IntentAction] = Field(min_length=1, max_length=6)
    ambiguous: bool

    @field_validator("actions")
    @classmethod
    def reject_duplicate_actions(cls, actions: list[IntentAction]) -> list[IntentAction]:
        """Avoid repeating the same operation with identical arguments."""
        seen: set[tuple[object, ...]] = set()
        for action in actions:
            signature = (
                action.kind,
                tuple(" ".join(ref.casefold().split()) for ref in action.course_references),
                action.list_scope,
                action.student_id.casefold() if action.student_id else None,
                action.score,
            )
            if signature in seen:
                raise ValueError("duplicate actions are not allowed")
            seen.add(signature)
        return actions
