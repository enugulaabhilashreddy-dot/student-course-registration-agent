"""Typed LangGraph state and safe student-field update helpers."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from app.schemas.student import StudentInformation, StudentRegistrationDetails
from app.schemas.tool_results import EligibilityResult, RegistrationResult, RegistrationStatusResult

STUDENT_FIELDS = ("student_name", "student_id", "course_id", "score")


class StudentRegistrationState(TypedDict, total=False):
    """Conversation, inquiry, and registration data maintained by the graph."""

    messages: Annotated[list[AnyMessage], add_messages]
    student_name: str | None
    student_id: str | None
    course_id: str | None
    score: int | float | None
    missing_fields: list[str]
    eligibility_result: EligibilityResult | None
    validation_errors: list[str]
    confirmation_status: Literal["not_requested", "pending", "confirmed", "declined"]
    confirmation_fingerprint: str | None
    registration_status: Literal["not_started", "registered", "failed"]
    registration_result: RegistrationResult | None
    current_intent: dict[str, object] | None
    intent_error: str | None
    inquiry_errors: list[str]
    registration_active: bool
    active_inquiry: Literal["personal_eligibility", "registration_status"] | None
    inquiry_course_ids: list[str]
    inquiry_score: int | float | None
    inquiry_student_id: str | None
    inquiry_missing_fields: list[str]
    eligibility_inquiry_results: list[EligibilityResult]
    registration_lookup_results: list[RegistrationStatusResult]
    last_inquired_course_ids: list[str]


def create_initial_state() -> StudentRegistrationState:
    """Return a fully initialized state with no student details collected."""
    return StudentRegistrationState(
        messages=[],
        student_name=None,
        student_id=None,
        course_id=None,
        score=None,
        missing_fields=list(STUDENT_FIELDS),
        eligibility_result=None,
        validation_errors=[],
        confirmation_status="not_requested",
        confirmation_fingerprint=None,
        registration_status="not_started",
        registration_result=None,
        current_intent=None,
        intent_error=None,
        inquiry_errors=[],
        registration_active=False,
        active_inquiry=None,
        inquiry_course_ids=[],
        inquiry_score=None,
        inquiry_student_id=None,
        inquiry_missing_fields=[],
        eligibility_inquiry_results=[],
        registration_lookup_results=[],
        last_inquired_course_ids=[],
    )


def apply_student_updates(
    state: StudentRegistrationState,
    updates: StudentInformation | Mapping[str, object],
) -> StudentRegistrationState:
    """Merge supplied student values, retaining old values where updates are None.

    Any supplied non-None value replaces the current value, so corrections are
    supported. The input is validated before the state copy is changed.
    """
    if isinstance(updates, StudentInformation):
        update_values = updates.model_dump(exclude_unset=True)
    else:
        update_values = StudentInformation.model_validate(updates).model_dump(exclude_unset=True)

    merged = StudentRegistrationState(state)
    changed = False
    for field_name in STUDENT_FIELDS:
        value = update_values.get(field_name)
        if value is not None:
            current_value = merged.get(field_name)
            if _same_student_value(field_name, current_value, value):
                continue
            merged[field_name] = value  # type: ignore[literal-required]
            changed = True

    if changed:
        merged["eligibility_result"] = None
        merged["validation_errors"] = []
        merged["confirmation_status"] = "not_requested"
        merged["confirmation_fingerprint"] = None

    merged["missing_fields"] = [
        field_name for field_name in STUDENT_FIELDS if merged.get(field_name) is None
    ]
    return merged


def _same_student_value(field_name: str, current: object, incoming: object) -> bool:
    """Compare values using ID semantics while preserving meaningful changes."""
    if current is None:
        return False
    if field_name in {"student_id", "course_id"}:
        return (
            isinstance(current, str)
            and isinstance(incoming, str)
            and current.strip().casefold() == incoming.strip().casefold()
        )
    return current == incoming


def student_details_fingerprint(state: StudentRegistrationState) -> str:
    """Create a stable fingerprint for the exact validated registration details."""
    details = StudentRegistrationDetails.model_validate(
        {field_name: state.get(field_name) for field_name in STUDENT_FIELDS}
    )
    canonical_details = {
        "student_name": details.student_name,
        "student_id": details.student_id.strip().casefold(),
        "course_id": details.course_id.strip().casefold(),
        "score": float(details.score),
    }
    encoded = json.dumps(canonical_details, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
