"""Tests for course catalogue tools."""

import json

import pytest

from app.storage.json_storage import JsonStorageError
from app.tools.course_tools import (
    CourseDataError,
    find_course_references_in_text,
    get_available_courses,
    load_courses,
    resolve_course_reference,
)


def write_courses(path, courses):
    path.write_text(json.dumps(courses), encoding="utf-8")
    return path


def course(course_id="C101", available=True, minimum_score=60):
    return {
        "course_id": course_id,
        "course_name": "Artificial Intelligence",
        "category": "Artificial Intelligence",
        "description": "AI foundations.",
        "minimum_score": minimum_score,
        "available": available,
    }


def test_get_available_courses_returns_only_available_courses(tmp_path):
    path = write_courses(tmp_path / "courses.json", [course(), course("C102", False)])

    assert [item["course_id"] for item in get_available_courses(path)] == ["C101"]


def test_get_available_courses_reports_missing_file(tmp_path):
    with pytest.raises(JsonStorageError, match="does not exist"):
        get_available_courses(tmp_path / "missing.json")


def test_get_available_courses_reports_malformed_json(tmp_path):
    path = tmp_path / "courses.json"
    path.write_text("not json", encoding="utf-8")

    with pytest.raises(JsonStorageError, match="Invalid JSON"):
        get_available_courses(path)


def test_load_courses_rejects_invalid_course_shape(tmp_path):
    path = write_courses(tmp_path / "courses.json", [{"course_id": "C101"}])

    with pytest.raises(CourseDataError, match="missing fields"):
        load_courses(path)


def test_load_courses_rejects_invalid_threshold(tmp_path):
    path = write_courses(tmp_path / "courses.json", [course(minimum_score=101)])

    with pytest.raises(CourseDataError, match="minimum_score"):
        load_courses(path)


def test_load_courses_rejects_duplicate_ids_case_insensitively(tmp_path):
    path = write_courses(tmp_path / "courses.json", [course("C101"), course("c101")])

    with pytest.raises(CourseDataError, match="duplicates course_id"):
        load_courses(path)


def test_load_courses_rejects_blank_course_id(tmp_path):
    path = write_courses(tmp_path / "courses.json", [course("  ")])

    with pytest.raises(CourseDataError, match="empty text field"):
        load_courses(path)


def test_course_aliases_are_optional_and_resolvable(tmp_path):
    record = course()
    record["aliases"] = ["AI", "Artificial Intelligence"]
    path = write_courses(tmp_path / "courses.json", [record])
    loaded = load_courses(path)

    assert loaded[0]["aliases"] == ["AI", "Artificial Intelligence"]
    assert [item["course_id"] for item in resolve_course_reference("AI", loaded)] == ["C101"]
    assert [item["course_id"] for item in find_course_references_in_text("Tell me about AI", loaded)] == ["C101"]


def test_alias_collisions_are_returned_for_safe_clarification():
    catalogue = [
        {**course("C101"), "aliases": ["AI"]},
        {**course("C102"), "aliases": ["AI"]},
    ]

    assert [item["course_id"] for item in resolve_course_reference("AI", catalogue)] == ["C101", "C102"]
