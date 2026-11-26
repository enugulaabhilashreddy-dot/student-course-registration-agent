"""Tools for reading the configured course catalogue."""

from __future__ import annotations

import re
from pathlib import Path
from typing import NotRequired, TypedDict

from app.storage.json_storage import read_json_file


class CourseRecord(TypedDict):
    """A course record as stored in ``data/courses.json``."""

    course_id: str
    course_name: str
    category: str
    description: str
    minimum_score: int
    available: bool
    aliases: NotRequired[list[str]]


class CourseDataError(ValueError):
    """Raised when the course JSON has an unexpected structure or values."""


def default_courses_path() -> Path:
    """Return the project course data path independent of the working directory."""
    return Path(__file__).resolve().parents[2] / "data" / "courses.json"


def load_courses(courses_path: Path | None = None) -> list[CourseRecord]:
    """Load and validate every course record from the JSON catalogue."""
    path = courses_path or default_courses_path()
    raw_courses = read_json_file(path)
    if not isinstance(raw_courses, list):
        raise CourseDataError(f"Course data in {path} must be a JSON array.")

    courses: list[CourseRecord] = []
    course_ids: set[str] = set()
    for index, raw_course in enumerate(raw_courses):
        if not isinstance(raw_course, dict):
            raise CourseDataError(f"Course record {index} in {path} must be an object.")

        required_fields = {
            "course_id",
            "course_name",
            "category",
            "description",
            "minimum_score",
            "available",
        }
        if not required_fields.issubset(raw_course):
            missing = sorted(required_fields.difference(raw_course))
            raise CourseDataError(
                f"Course record {index} in {path} is missing fields: {', '.join(missing)}."
            )

        text_fields = ("course_id", "course_name", "category", "description")
        if any(not isinstance(raw_course[field], str) for field in text_fields):
            raise CourseDataError(f"Course record {index} in {path} has non-text fields.")
        if any(not raw_course[field].strip() for field in text_fields):
            raise CourseDataError(f"Course record {index} in {path} has an empty text field.")
        normalized_course_id = raw_course["course_id"].strip().casefold()
        if normalized_course_id in course_ids:
            raise CourseDataError(
                f"Course record {index} in {path} duplicates course_id {raw_course['course_id']}."
            )
        course_ids.add(normalized_course_id)
        if type(raw_course["minimum_score"]) is not int or not 0 <= raw_course["minimum_score"] <= 100:
            raise CourseDataError(
                f"Course record {index} in {path} must have a minimum_score from 0 to 100."
            )
        if type(raw_course["available"]) is not bool:
            raise CourseDataError(f"Course record {index} in {path} must have a boolean available field.")

        aliases = raw_course.get("aliases", [])
        if not isinstance(aliases, list) or any(
            not isinstance(alias, str) or not alias.strip() for alias in aliases
        ):
            raise CourseDataError(f"Course record {index} in {path} must have non-empty text aliases.")

        course = CourseRecord(
            course_id=raw_course["course_id"],
            course_name=raw_course["course_name"],
            category=raw_course["category"],
            description=raw_course["description"],
            minimum_score=raw_course["minimum_score"],
            available=raw_course["available"],
        )
        if aliases:
            course["aliases"] = list(dict.fromkeys(alias.strip() for alias in aliases))
        courses.append(course)
    return courses


def get_available_courses(courses_path: Path | None = None) -> list[CourseRecord]:
    """Return structured records for courses currently marked available."""
    return [course for course in load_courses(courses_path) if course["available"]]


def resolve_course_reference(
    reference: str,
    courses: list[CourseRecord],
) -> list[CourseRecord]:
    """Return all exact ID, name, or configured alias matches for a reference.

    A list is returned so callers can ask a clarification question when aliases
    collide instead of silently selecting a course.
    """
    normalized_reference = _normalized_tokens(reference)
    if not normalized_reference:
        return []

    matches: list[CourseRecord] = []
    for course in courses:
        values = [course["course_id"], course["course_name"], *course.get("aliases", [])]
        if any(_normalized_tokens(value) == normalized_reference for value in values):
            matches.append(course)
    return matches


def find_course_references_in_text(
    text: str,
    courses: list[CourseRecord],
) -> list[CourseRecord]:
    """Find course IDs, full names, and configured aliases explicitly in text."""
    text_tokens = _tokenize(text)
    matches: list[CourseRecord] = []
    for course in courses:
        references = [course["course_id"], course["course_name"], *course.get("aliases", [])]
        if any(_contains_token_sequence(text_tokens, _tokenize(reference)) for reference in references):
            matches.append(course)
    return matches


def _normalized_tokens(value: str) -> tuple[str, ...]:
    """Normalize identifiers and natural-language names for exact comparison."""
    return tuple(_tokenize(value))


def _tokenize(value: str) -> list[str]:
    """Return lowercase alphanumeric tokens, keeping IDs such as C101 intact."""
    return re.findall(r"[a-z0-9]+", value.casefold())


def _contains_token_sequence(haystack: list[str], needle: list[str]) -> bool:
    """Return whether all needle tokens appear contiguously in the text tokens."""
    if not needle or len(needle) > len(haystack):
        return False
    return any(
        haystack[index : index + len(needle)] == needle
        for index in range(len(haystack) - len(needle) + 1)
    )
