"""Registration operations backed by the JSON mock store."""

from __future__ import annotations

import math
import uuid
from pathlib import Path
from typing import TypedDict

from app.storage.json_storage import (
    JsonStorageError,
    exclusive_file_lock,
    read_json_file,
    write_json_file_atomic,
)
from app.tools.course_tools import default_courses_path
from app.tools.eligibility_tools import check_course_eligibility


class RegistrationRecord(TypedDict):
    """A successful registration saved in ``data/registrations.json``."""

    registration_id: str
    student_name: str
    student_id: str
    course_id: str
    score: int | float


class RegistrationError(ValueError):
    """Raised when registration details or existing registration data are invalid."""


def default_registrations_path() -> Path:
    """Return the project registration data path independent of the working directory."""
    return Path(__file__).resolve().parents[2] / "data" / "registrations.json"


def register_student(
    student_name: str,
    student_id: str,
    course_id: str,
    score: int | float,
    registrations_path: Path | None = None,
    courses_path: Path | None = None,
) -> RegistrationRecord:
    """Register an eligible student and persist the record atomically.

    The conversation graph will enforce explicit confirmation before invoking
    this tool. This function independently validates details, course eligibility,
    storage shape, and duplicate registration.
    """
    normalized_name = _required_text(student_name, "student_name")
    normalized_student_id = _required_text(student_id, "student_id")
    normalized_course_id = _required_text(course_id, "course_id")
    _validate_score(score)

    eligibility = check_course_eligibility(
        normalized_course_id,
        score,
        courses_path=courses_path or default_courses_path(),
    )
    if not eligibility["eligible"]:
        raise RegistrationError(eligibility["reason"])

    path = registrations_path or default_registrations_path()
    with exclusive_file_lock(path):
        registrations = read_json_file(path)
        if not isinstance(registrations, list):
            raise RegistrationError(f"Registration data in {path} must be a JSON array.")

        seen_registration_keys: set[tuple[str, str]] = set()
        seen_registration_ids: set[str] = set()
        for index, item in enumerate(registrations):
            _validate_existing_record(item, index)
            registration_key = (
                item["student_id"].strip().casefold(),
                item["course_id"].strip().casefold(),
            )
            if registration_key in seen_registration_keys:
                raise RegistrationError(
                    f"Registration data in {path} contains a duplicate student/course pair."
                )
            if item["registration_id"] in seen_registration_ids:
                raise RegistrationError(f"Registration data in {path} contains a duplicate registration ID.")
            seen_registration_keys.add(registration_key)
            seen_registration_ids.add(item["registration_id"])

        duplicate = any(
            item["student_id"].strip().casefold() == normalized_student_id.casefold()
            and item["course_id"].strip().casefold() == normalized_course_id.casefold()
            for item in registrations
        )
        if duplicate:
            raise RegistrationError(
                f"Student {normalized_student_id} is already registered for {normalized_course_id}."
            )

        record = RegistrationRecord(
            registration_id=str(uuid.uuid4()),
            student_name=normalized_name,
            student_id=normalized_student_id,
            course_id=eligibility["course_id"],
            score=score,
        )
        registrations.append(dict(record))
        write_json_file_atomic(path, registrations)
    return record


def get_registration_status(
    student_id: str,
    course_id: str,
    registrations_path: Path | None = None,
) -> dict[str, object]:
    """Check whether a student/course pair exists in the JSON registration store.

    The result intentionally omits the student's name, score, and registration
    identifier. Both identifiers are required to narrow the lookup.
    """
    normalized_student_id = _required_text(student_id, "student_id")
    normalized_course_id = _required_text(course_id, "course_id")
    path = registrations_path or default_registrations_path()
    registrations = read_json_file(path)
    if not isinstance(registrations, list):
        raise RegistrationError(f"Registration data in {path} must be a JSON array.")

    registered = False
    for index, record in enumerate(registrations):
        _validate_existing_record(record, index)
        if (
            record["student_id"].strip().casefold() == normalized_student_id.casefold()
            and record["course_id"].strip().casefold() == normalized_course_id.casefold()
        ):
            registered = True

    return {
        "student_id": normalized_student_id,
        "course_id": normalized_course_id,
        "registered": registered,
    }


def _required_text(value: str, field_name: str) -> str:
    """Return stripped non-empty text or raise a clear validation error."""
    if not isinstance(value, str) or not value.strip():
        raise RegistrationError(f"{field_name} must be a non-empty string.")
    return value.strip()


def _validate_score(score: int | float) -> None:
    """Validate that a score is numeric and within the inclusive percentage range."""
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise RegistrationError("score must be a number between 0 and 100.")
    if not 0 <= score <= 100:
        raise RegistrationError("score must be between 0 and 100 inclusive.")
    if isinstance(score, float) and not math.isfinite(score):
        raise RegistrationError("score must be between 0 and 100 inclusive.")


def _validate_existing_record(record: object, index: int) -> None:
    """Fail closed if existing registration data cannot be trusted."""
    required_fields = {"registration_id", "student_name", "student_id", "course_id", "score"}
    if not isinstance(record, dict) or not required_fields.issubset(record):
        raise RegistrationError(f"Registration record {index} is missing required fields or is not an object.")
    for field_name in ("registration_id", "student_name", "student_id", "course_id"):
        if not isinstance(record[field_name], str) or not record[field_name].strip():
            raise RegistrationError(f"Registration record {index} has an invalid {field_name}.")
    try:
        _validate_score(record["score"])
    except RegistrationError as error:
        raise RegistrationError(f"Registration record {index} has an invalid score: {error}") from error
