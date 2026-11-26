"""Tests for JSON-backed student registration."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from app.storage.json_storage import JsonStorageError
from app.tools.registration_tools import RegistrationError, get_registration_status, register_student


def write_courses(path):
    path.write_text(
        json.dumps(
            [
                {
                    "course_id": "C101",
                    "course_name": "Artificial Intelligence",
                    "category": "Artificial Intelligence",
                    "description": "AI foundations.",
                    "minimum_score": 60,
                    "available": True,
                }
            ]
        ),
        encoding="utf-8",
    )
    return path


def setup_paths(tmp_path):
    courses_path = write_courses(tmp_path / "courses.json")
    registrations_path = tmp_path / "registrations.json"
    registrations_path.write_text("[]", encoding="utf-8")
    return courses_path, registrations_path


def register(registrations_path, courses_path, **overrides):
    details = {
        "student_name": "Riya Sharma",
        "student_id": "S1001",
        "course_id": "C101",
        "score": 80,
    }
    details.update(overrides)
    return register_student(
        **details,
        registrations_path=registrations_path,
        courses_path=courses_path,
    )


def test_register_student_appends_record_with_id(tmp_path):
    courses_path, registrations_path = setup_paths(tmp_path)

    record = register(registrations_path, courses_path)
    stored = json.loads(registrations_path.read_text(encoding="utf-8"))

    assert record["registration_id"]
    assert record["student_id"] == "S1001"
    assert stored == [record]


def test_register_student_rejects_duplicate_student_course_pair(tmp_path):
    courses_path, registrations_path = setup_paths(tmp_path)
    register(registrations_path, courses_path)

    with pytest.raises(RegistrationError, match="already registered"):
        register(registrations_path, courses_path, student_id="s1001", course_id="c101")


def test_get_registration_status_matches_student_and_course_case_insensitively(tmp_path):
    courses_path, registrations_path = setup_paths(tmp_path)
    register(registrations_path, courses_path)

    found = get_registration_status("s1001", "c101", registrations_path)
    not_found = get_registration_status("S1002", "C101", registrations_path)

    assert found == {"student_id": "s1001", "course_id": "c101", "registered": True}
    assert not_found == {"student_id": "S1002", "course_id": "C101", "registered": False}


def test_get_registration_status_reports_malformed_storage(tmp_path):
    registrations_path = tmp_path / "registrations.json"
    registrations_path.write_text("{invalid", encoding="utf-8")

    with pytest.raises(JsonStorageError, match="Invalid JSON"):
        get_registration_status("S1001", "C101", registrations_path)


def test_register_student_rejects_ineligible_student(tmp_path):
    courses_path, registrations_path = setup_paths(tmp_path)

    with pytest.raises(RegistrationError, match="below the minimum"):
        register(registrations_path, courses_path, score=59)
    assert json.loads(registrations_path.read_text(encoding="utf-8")) == []


@pytest.mark.parametrize("course_id", ["C999", "C102"])
def test_register_student_rejects_unknown_or_unavailable_course(tmp_path, course_id):
    courses_path = write_courses(tmp_path / "courses.json")
    courses = json.loads(courses_path.read_text(encoding="utf-8"))
    courses.append(
        {
            "course_id": "C102",
            "course_name": "Unavailable Course",
            "category": "AI",
            "description": "Unavailable.",
            "minimum_score": 0,
            "available": False,
        }
    )
    courses_path.write_text(json.dumps(courses), encoding="utf-8")
    registrations_path = tmp_path / "registrations.json"
    registrations_path.write_text("[]", encoding="utf-8")

    with pytest.raises(RegistrationError):
        register(registrations_path, courses_path, course_id=course_id)
    assert json.loads(registrations_path.read_text(encoding="utf-8")) == []


def test_register_student_rejects_invalid_score(tmp_path):
    courses_path, registrations_path = setup_paths(tmp_path)

    with pytest.raises(RegistrationError, match="between 0 and 100"):
        register(registrations_path, courses_path, score=150)


def test_register_student_rejects_extremely_large_integer_score(tmp_path):
    courses_path, registrations_path = setup_paths(tmp_path)

    with pytest.raises(RegistrationError, match="between 0 and 100"):
        register(registrations_path, courses_path, score=10**1000)


def test_register_student_reports_missing_registration_file(tmp_path):
    courses_path = write_courses(tmp_path / "courses.json")

    with pytest.raises(JsonStorageError, match="does not exist"):
        register_student("Riya", "S1001", "C101", 80, tmp_path / "missing.json", courses_path)


def test_register_student_reports_malformed_registration_file(tmp_path):
    courses_path = write_courses(tmp_path / "courses.json")
    registrations_path = tmp_path / "registrations.json"
    registrations_path.write_text("{invalid", encoding="utf-8")

    with pytest.raises(JsonStorageError, match="Invalid JSON"):
        register(registrations_path, courses_path)


def test_register_student_rejects_non_array_registration_data(tmp_path):
    courses_path = write_courses(tmp_path / "courses.json")
    registrations_path = tmp_path / "registrations.json"
    registrations_path.write_text("{}", encoding="utf-8")

    with pytest.raises(RegistrationError, match="must be a JSON array"):
        register(registrations_path, courses_path)


def test_register_student_rejects_malformed_existing_record(tmp_path):
    courses_path = write_courses(tmp_path / "courses.json")
    registrations_path = tmp_path / "registrations.json"
    registrations_path.write_text('[{"student_id": "S1001"}]', encoding="utf-8")

    with pytest.raises(RegistrationError, match="missing required fields"):
        register(registrations_path, courses_path)


def test_register_student_serializes_concurrent_requests(tmp_path):
    courses_path, registrations_path = setup_paths(tmp_path)

    def attempt_registration():
        try:
            return register(registrations_path, courses_path)
        except RegistrationError:
            return None

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(lambda _: attempt_registration(), range(8)))

    stored = json.loads(registrations_path.read_text(encoding="utf-8"))
    assert sum(result is not None for result in results) == 1
    assert len(stored) == 1




@pytest.mark.parametrize("field", ["student_name", "student_id", "course_id"])
def test_register_student_requires_non_empty_text_fields(tmp_path, field):
    courses_path, registrations_path = setup_paths(tmp_path)

    with pytest.raises(RegistrationError, match="non-empty string"):
        register(registrations_path, courses_path, **{field: "  "})
