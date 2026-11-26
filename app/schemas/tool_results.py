"""Pydantic response models shared by registration business tools."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class EligibilityResult(BaseModel):
    """Structured result for an eligibility check."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    course_id: str = Field(min_length=1)
    score: int | float = Field(ge=0, le=100, allow_inf_nan=False)
    minimum_score: int | None = Field(default=None, ge=0, le=100)
    eligible: bool
    reason: str = Field(min_length=1)

    @field_validator("score", mode="before")
    @classmethod
    def reject_boolean_score(cls, value: Any) -> Any:
        """Reject booleans, which are integer subclasses in Python."""
        if isinstance(value, bool):
            raise ValueError("score must be a number between 0 and 100")
        return value


class RegistrationResult(BaseModel):
    """Structured result for a successful registration."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    registration_id: str = Field(min_length=1)
    student_name: str = Field(min_length=1)
    student_id: str = Field(min_length=1)
    course_id: str = Field(min_length=1)
    score: int | float = Field(ge=0, le=100, allow_inf_nan=False)

    @field_validator("score", mode="before")
    @classmethod
    def reject_boolean_score(cls, value: Any) -> Any:
        """Reject booleans, which are integer subclasses in Python."""
        if isinstance(value, bool):
            raise ValueError("score must be a number between 0 and 100")
        return value


class RegistrationStatusResult(BaseModel):
    """Privacy-limited result for a student/course registration lookup."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    student_id: str = Field(min_length=1)
    course_id: str = Field(min_length=1)
    registered: bool
