"""End-to-end registration scenarios using temporary JSON storage and TestClient."""

import json

import pytest
from fastapi.testclient import TestClient

from app.agent.graph import build_collection_graph
from app.main import create_app
from app.schemas.intents import IntentAction, MessageAnalysis
from app.schemas.student import StudentInformation
from app.tools.eligibility_tools import check_course_eligibility
from app.tools.registration_tools import register_student


def write_course_catalog(path):
    """Create a small isolated catalogue for registration workflow tests."""
    courses = [
        {
            "course_id": "C101",
            "course_name": "Artificial Intelligence",
            "category": "Artificial Intelligence",
            "description": "AI foundations.",
            "minimum_score": 60,
            "available": True,
        },
        {
            "course_id": "C102",
            "course_name": "Unavailable Course",
            "category": "Artificial Intelligence",
            "description": "A course with no available seats.",
            "minimum_score": 50,
            "available": False,
        },
        {
            "course_id": "C103",
            "course_name": "Deep Learning",
            "category": "Deep Learning",
            "description": "Neural network fundamentals.",
            "minimum_score": 70,
            "available": True,
        },
    ]
    path.write_text(json.dumps(courses), encoding="utf-8")
    return path


def build_test_client(tmp_path, extraction_responses):
    """Build the real workflow around deterministic extraction and temporary storage."""
    courses_path = write_course_catalog(tmp_path / "courses.json")
    registrations_path = tmp_path / "registrations.json"
    registrations_path.write_text("[]", encoding="utf-8")

    def extractor(message):
        return StudentInformation.model_validate(extraction_responses.get(message, {}))

    graph = build_collection_graph(
        extractor=extractor,
        eligibility_checker=lambda course_id, score: check_course_eligibility(
            course_id,
            score,
            courses_path=courses_path,
        ),
        registrar=lambda **details: register_student(
            **details,
            registrations_path=registrations_path,
            courses_path=courses_path,
        ),
        intent_classifier=lambda _message, _state: MessageAnalysis(
            actions=[IntentAction(
                kind="registration",
                course_references=[],
                list_scope=None,
                student_id=None,
                score=None,
            )],
            ambiguous=False,
        ),
    )
    return TestClient(create_app(graph=graph)), registrations_path


def stored_registrations(path):
    """Read the isolated registration file used by one scenario."""
    return json.loads(path.read_text(encoding="utf-8"))


def test_successful_registration_revalidates_a_score_correction(tmp_path):
    details = {
        "student_name": "Asha Rao",
        "student_id": "S1001",
        "course_id": "C101",
        "score": 80,
    }
    client, registrations_path = build_test_client(
        tmp_path,
        {
            "Register Asha Rao S1001 for C101 with score 80": details,
            "Actually, my score is 85%": {"score": 85},
        },
    )

    with client:
        initial = client.post(
            "/chat",
            json={"thread_id": "success-thread", "message": "Register Asha Rao S1001 for C101 with score 80"},
        )
        corrected = client.post(
            "/chat",
            json={"thread_id": "success-thread", "message": "Actually, my score is 85%"},
        )
        registered = client.post(
            "/chat",
            json={"thread_id": "success-thread", "message": "CONFIRM REGISTRATION"},
        )

    assert initial.status_code == corrected.status_code == registered.status_code == 200
    assert initial.json()["confirmation_status"] == "pending"
    assert corrected.json()["student_information"]["score"] == 85
    assert corrected.json()["eligibility_result"]["score"] == 85
    assert corrected.json()["confirmation_status"] == "pending"
    assert registered.json()["registration_status"] == "registered"
    assert registered.json()["registration_result"]["student_id"] == "S1001"
    assert stored_registrations(registrations_path)[0]["score"] == 85


def test_multi_turn_collection_requests_each_missing_field(tmp_path):
    client, registrations_path = build_test_client(
        tmp_path,
        {
            "I want to register for C101": {"course_id": "C101"},
            "My name is Asha Rao and my score is 80": {
                "student_name": "Asha Rao",
                "score": 80,
            },
            "My student ID is S1001": {"student_id": "S1001"},
        },
    )

    with client:
        course = client.post("/chat", json={"thread_id": "multi-turn", "message": "I want to register for C101"})
        name_score = client.post(
            "/chat",
            json={"thread_id": "multi-turn", "message": "My name is Asha Rao and my score is 80"},
        )
        student_id = client.post(
            "/chat",
            json={"thread_id": "multi-turn", "message": "My student ID is S1001"},
        )

    assert course.json()["missing_fields"] == ["student_name", "student_id", "score"]
    assert "name" in course.json()["reply"].lower()
    assert name_score.json()["missing_fields"] == ["student_id"]
    assert "student ID" in name_score.json()["reply"]
    assert student_id.json()["missing_fields"] == []
    assert student_id.json()["confirmation_status"] == "pending"
    assert stored_registrations(registrations_path) == []


def test_ineligible_student_can_correct_score_and_register(tmp_path):
    details = {
        "student_name": "Dev Shah",
        "student_id": "S2002",
        "course_id": "C103",
        "score": 65,
    }
    client, registrations_path = build_test_client(
        tmp_path,
        {
            "Register Dev for C103 with score 65": details,
            "Correct my score to 75": {"score": 75},
        },
    )

    with client:
        rejected = client.post(
            "/chat",
            json={"thread_id": "correction-thread", "message": "Register Dev for C103 with score 65"},
        )
        corrected = client.post(
            "/chat",
            json={"thread_id": "correction-thread", "message": "Correct my score to 75"},
        )
        registered = client.post(
            "/chat",
            json={"thread_id": "correction-thread", "message": "I confirm registration"},
        )

    assert rejected.json()["eligibility_result"]["eligible"] is False
    assert rejected.json()["confirmation_status"] == "not_requested"
    assert corrected.json()["eligibility_result"]["eligible"] is True
    assert corrected.json()["student_information"]["score"] == 75
    assert registered.json()["registration_status"] == "registered"
    assert stored_registrations(registrations_path)[0]["score"] == 75


@pytest.mark.parametrize(
    ("message", "course_id", "expected_reason"),
    [
        ("Try an unknown course", "C999", "does not exist"),
        ("Try an unavailable course", "C102", "not available"),
    ],
)
def test_unknown_and_unavailable_courses_cannot_be_registered(
    tmp_path,
    message,
    course_id,
    expected_reason,
):
    client, registrations_path = build_test_client(
        tmp_path,
        {
            message: {
                "student_name": "Riya Sharma",
                "student_id": "S3003",
                "course_id": course_id,
                "score": 90,
            }
        },
    )

    with client:
        response = client.post("/chat", json={"thread_id": "invalid-course", "message": message})

    body = response.json()
    assert response.status_code == 200
    assert body["eligibility_result"]["eligible"] is False
    assert expected_reason in body["eligibility_result"]["reason"]
    assert body["confirmation_status"] == "not_requested"
    assert stored_registrations(registrations_path) == []


def test_explicit_decline_does_not_write_registration(tmp_path):
    client, registrations_path = build_test_client(
        tmp_path,
        {
            "Register Riya for C101": {
                "student_name": "Riya Sharma",
                "student_id": "S3003",
                "course_id": "C101",
                "score": 80,
            }
        },
    )

    with client:
        pending = client.post("/chat", json={"thread_id": "decline-thread", "message": "Register Riya for C101"})
        declined = client.post(
            "/chat",
            json={"thread_id": "decline-thread", "message": "No, cancel my registration"},
        )

    assert pending.json()["confirmation_status"] == "pending"
    assert declined.json()["confirmation_status"] == "declined"
    assert declined.json()["registration_status"] == "not_started"
    assert stored_registrations(registrations_path) == []


def test_duplicate_registration_across_threads_is_rejected_by_storage_tool(tmp_path):
    request = {
        "student_name": "Riya Sharma",
        "student_id": "S3003",
        "course_id": "C101",
        "score": 80,
    }
    client, registrations_path = build_test_client(
        tmp_path,
        {"Register Riya for C101": request},
    )

    with client:
        first_pending = client.post(
            "/chat",
            json={"thread_id": "first-registration", "message": "Register Riya for C101"},
        )
        first_done = client.post(
            "/chat",
            json={"thread_id": "first-registration", "message": "CONFIRM REGISTRATION"},
        )
        second_pending = client.post(
            "/chat",
            json={"thread_id": "duplicate-registration", "message": "Register Riya for C101"},
        )
        second_attempt = client.post(
            "/chat",
            json={"thread_id": "duplicate-registration", "message": "CONFIRM REGISTRATION"},
        )

    assert first_pending.json()["confirmation_status"] == "pending"
    assert first_done.json()["registration_status"] == "registered"
    assert second_pending.json()["confirmation_status"] == "pending"
    assert second_attempt.json()["registration_status"] == "failed"
    assert len(stored_registrations(registrations_path)) == 1


def test_completed_registration_state_isolated_between_threads_for_different_courses(tmp_path):
    courses_path = tmp_path / "isolation-courses.json"
    courses_path.write_text(
        json.dumps([
            {
                "course_id": "C101",
                "course_name": "Artificial Intelligence",
                "category": "AI",
                "description": "AI foundations.",
                "minimum_score": 60,
                "available": True,
            },
            {
                "course_id": "C102",
                "course_name": "Machine Learning",
                "category": "ML",
                "description": "Machine learning foundations.",
                "minimum_score": 65,
                "available": True,
            },
        ]),
        encoding="utf-8",
    )
    registrations_path = tmp_path / "isolated-registrations.json"
    registrations_path.write_text("[]", encoding="utf-8")

    details_by_message = {
        "Register Asha Rao for C101": {
            "student_name": "Asha Rao", "student_id": "S1001", "course_id": "C101", "score": 80,
        },
        "Register Asha Rao for C102": {
            "student_name": "Asha Rao", "student_id": "S1001", "course_id": "C102", "score": 85,
        },
        "Try Asha Rao for C101 again": {
            "student_name": "Asha Rao", "student_id": "S1001", "course_id": "C101", "score": 80,
        },
    }
    registration_calls = []

    def registrar(**details):
        registration_calls.append(dict(details))
        return register_student(
            **details,
            registrations_path=registrations_path,
            courses_path=courses_path,
        )

    graph = build_collection_graph(
        extractor=lambda message: StudentInformation.model_validate(details_by_message.get(message, {})),
        eligibility_checker=lambda course_id, score: check_course_eligibility(
            course_id, score, courses_path=courses_path
        ),
        registrar=registrar,
        intent_classifier=lambda _message, _state: MessageAnalysis(
            actions=[IntentAction(
                kind="registration",
                course_references=[],
                list_scope=None,
                student_id=None,
                score=None,
            )],
            ambiguous=False,
        ),
    )

    thread_a = "registration-thread-a"
    thread_b = "registration-thread-b"
    client = TestClient(create_app(graph=graph))
    with client:
        a_pending = client.post("/chat", json={"thread_id": thread_a, "message": "Register Asha Rao for C101"}).json()
        a_done = client.post("/chat", json={"thread_id": thread_a, "message": "CONFIRM REGISTRATION"}).json()

        b_pending = client.post("/chat", json={"thread_id": thread_b, "message": "Register Asha Rao for C102"}).json()
        assert b_pending["registration_status"] == "not_started"
        assert b_pending["registration_result"] is None
        b_done = client.post("/chat", json={"thread_id": thread_b, "message": "CONFIRM REGISTRATION"}).json()

        a_repeated = client.post("/chat", json={"thread_id": thread_a, "message": "CONFIRM REGISTRATION"}).json()
        b_repeated = client.post("/chat", json={"thread_id": thread_b, "message": "CONFIRM REGISTRATION"}).json()
        a_checkpoint = client.get(f"/conversation/{thread_a}").json()
        b_checkpoint = client.get(f"/conversation/{thread_b}").json()
        calls_after_repeats = len(registration_calls)

        duplicate_pending = client.post(
            "/chat", json={"thread_id": "registration-thread-c", "message": "Try Asha Rao for C101 again"}
        ).json()
        duplicate_attempt = client.post(
            "/chat", json={"thread_id": "registration-thread-c", "message": "CONFIRM REGISTRATION"}
        ).json()

    assert a_pending["thread_id"] == a_done["thread_id"] == thread_a
    assert b_pending["thread_id"] == b_done["thread_id"] == thread_b
    assert a_done["registration_status"] == b_done["registration_status"] == "registered"
    assert a_done["registration_result"]["course_id"] == "C101"
    assert b_done["registration_result"]["course_id"] == "C102"

    assert a_repeated["registration_status"] == b_repeated["registration_status"] == "registered"
    assert a_repeated["registration_result"] == a_done["registration_result"]
    assert b_repeated["registration_result"] == b_done["registration_result"]
    assert calls_after_repeats == 2

    assert a_checkpoint["registration_result"]["course_id"] == "C101"
    assert b_checkpoint["registration_result"]["course_id"] == "C102"
    assert duplicate_pending["confirmation_status"] == "pending"
    assert duplicate_attempt["registration_status"] == "failed"
    assert len(registration_calls) == 3
    records = stored_registrations(registrations_path)
    assert {(record["student_id"], record["course_id"]) for record in records} == {
        ("S1001", "C101"), ("S1001", "C102"),
    }


def test_invalid_student_score_fails_closed_without_registration(tmp_path):
    client, registrations_path = build_test_client(
        tmp_path,
        {"My score is 150%": {"score": 150}},
    )

    with client:
        response = client.post(
            "/chat",
            json={"thread_id": "invalid-score", "message": "My score is 150%"},
        )

    body = response.json()
    assert response.status_code == 200
    assert body["student_information"]["score"] is None
    assert body["registration_status"] == "not_started"
    assert "rephrase" in body["reply"].lower()
    assert stored_registrations(registrations_path) == []


def test_registration_storage_error_is_reported_without_overwriting_data(tmp_path):
    client, registrations_path = build_test_client(
        tmp_path,
        {
            "Register Riya for C101": {
                "student_name": "Riya Sharma",
                "student_id": "S3003",
                "course_id": "C101",
                "score": 80,
            }
        },
    )
    registrations_path.write_text("{malformed", encoding="utf-8")

    with client:
        pending = client.post(
            "/chat",
            json={"thread_id": "storage-error", "message": "Register Riya for C101"},
        )
        result = client.post(
            "/chat",
            json={"thread_id": "storage-error", "message": "CONFIRM REGISTRATION"},
        )

    assert pending.json()["confirmation_status"] == "pending"
    assert result.json()["registration_status"] == "failed"
    assert "could not be completed" in result.json()["reply"].lower()
    assert registrations_path.read_text(encoding="utf-8") == "{malformed"
