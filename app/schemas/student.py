"""Validated student information and registration detail models."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class StudentInformation(BaseModel):
    """Partially collected student fields; omitted values remain unset."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    student_name: str | None = None
    student_id: str | None = None
    course_id: str | None = None
    score: int | float | None = Field(default=None, ge=0, le=100, allow_inf_nan=False)

    @field_validator("student_name", "student_id", "course_id", mode="before")
    @classmethod
    def validate_optional_text(cls, value: Any) -> Any:
        """Reject blank text while allowing fields that were not provided."""
        if value is None:
            return None
        if not isinstance(value, str) or not value.strip():
            raise ValueError("must be a non-empty string")
        return value.strip()

    @field_validator("score", mode="before")
    @classmethod
    def reject_boolean_score(cls, value: Any) -> Any:
        """Prevent Python booleans from being accepted as numeric scores."""
        if isinstance(value, bool):
            raise ValueError("score must be a number between 0 and 100")
        return value


class StudentRegistrationDetails(StudentInformation):
    """Complete, validated details required to register a student."""

    student_name: str = Field(min_length=1)
    student_id: str = Field(min_length=1)
    course_id: str = Field(min_length=1)
    score: int | float = Field(ge=0, le=100, allow_inf_nan=False)
