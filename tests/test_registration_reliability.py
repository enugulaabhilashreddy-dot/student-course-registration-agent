"""Reliability regressions for field-aware registration and confirmation safety."""

from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from app.agent.graph import build_collection_graph, invoke_turn
from app.main import create_app
from app.schemas.intents import IntentAction, MessageAnalysis
from app.schemas.student import StudentInformation


DETAILS = {
    "student_name": "Asha Rao",
    "student_id": "1000",
    "course_id": "C101",
    "score": 80,
}


def intent(kind="registration"):
    return MessageAnalysis(
        actions=[IntentAction(
            kind=kind,
            course_references=[],
            list_scope=None,
            student_id=None,
            score=None,
        )],
        ambiguous=False,
    )


def build_graph(extractions, *, classifier=None, checker_calls=None, registrar_calls=None):
    def extract(message):
        return StudentInformation.model_validate(extractions.get(message, {}))

    def check(course_id, score):
        if checker_calls is not None:
            checker_calls.append((course_id, score))
        return {
            "course_id": course_id,
            "score": score,
            "minimum_score": 60,
            "eligible": score >= 60,
            "reason": "Test eligibility result.",
        }

    def register(**details):
        if registrar_calls is not None:
            registrar_calls.append(details)
        return {"registration_id": "REG-RELIABILITY", **details}

    return build_collection_graph(
        extractor=extract,
        eligibility_checker=check,
        registrar=register,
        intent_classifier=classifier or (lambda _message, _state: intent()),
    )


@pytest.mark.parametrize("reply", ["1000", "It's 1000.", "student id is 1000"])
def test_numeric_student_id_is_read_as_the_pending_field(reply):
    graph = build_graph({"Register Asha for C101": {
        "student_name": "Asha Rao", "course_id": "C101", "score": 80,
    }})

    first = invoke_turn("Register Asha for C101", graph=graph, thread_id=f"id-{reply}")
    complete = invoke_turn(reply, graph=graph, thread_id=f"id-{reply}")

    assert first["missing_fields"] == ["student_id"]
    assert complete["student_id"] == "1000"
    assert complete["missing_fields"] == []
    assert complete["eligibility_result"].eligible


def test_name_and_score_in_one_message_are_collected_together():
    full = {"student_name": "Asha Rao", "student_id": "1000", "course_id": "C101", "score": 80}
    graph = build_graph({"Register Asha Rao for C101": full})

    state = invoke_turn("Register Asha Rao for C101", graph=graph)

    assert state["student_name"] == "Asha Rao"
    assert state["score"] == 80
    assert state["confirmation_status"] == "pending"


def test_score_correction_preserves_course_and_requires_fresh_confirmation():
    calls, registrations = [], []
    classifier = lambda message, _state: intent(
        "course_details" if message.startswith("Actually") else "registration"
    )
    graph = build_graph(
        {"Register Asha for C101": DETAILS, "Actually, my score is 85%": {"score": 85}},
        classifier=classifier,
        checker_calls=calls,
        registrar_calls=registrations,
    )

    pending = invoke_turn("Register Asha for C101", graph=graph)
    old_fingerprint = pending["confirmation_fingerprint"]
    corrected = invoke_turn("Actually, my score is 85%", pending, graph)
    registered = invoke_turn("CONFIRM REGISTRATION", corrected, graph)

    assert corrected["course_id"] == "C101"
    assert corrected["score"] == 85
    assert corrected["confirmation_fingerprint"] != old_fingerprint
    assert corrected["eligibility_result"].score == 85
    assert calls == [("C101", 80), ("C101", 85), ("C101", 85)]
    assert registered["registration_status"] == "registered"
    assert registrations[0]["score"] == 85


def test_course_correction_after_eligibility_revalidates_new_course():
    calls, registrations = [], []
    classifier = lambda message, _state: intent(
        "course_details" if message.startswith("Actually") else "registration"
    )
    graph = build_graph(
        {"Initial": DETAILS, "Actually, switch course to C103": {"course_id": "C103"}},
        classifier=classifier,
        checker_calls=calls,
        registrar_calls=registrations,
    )

    pending = invoke_turn("Initial", graph=graph)
    corrected = invoke_turn("Actually, switch course to C103", pending, graph)
    completed = invoke_turn("CONFIRM REGISTRATION", corrected, graph)

    assert corrected["course_id"] == "C103"
    assert corrected["eligibility_result"].course_id == "C103"
    assert corrected["confirmation_status"] == "pending"
    assert calls == [("C101", 80), ("C103", 80), ("C103", 80)]
    assert completed["registration_result"].course_id == "C103"
    assert registrations[0]["course_id"] == "C103"


@pytest.mark.parametrize(
    "message",
    [
        "Actually, my student ID is 2001",
        "I entered the wrong course. Change it to C101.",
    ],
)
def test_corrections_after_completed_registration_are_referred_without_mutation(message):
    calls, registrations = [], []
    graph = build_graph({"Initial": DETAILS}, checker_calls=calls, registrar_calls=registrations)
    pending = invoke_turn("Initial", graph=graph, thread_id=f"completed-correction-{message[:8]}")
    completed = invoke_turn(
        "CONFIRM REGISTRATION", graph=graph, thread_id=f"completed-correction-{message[:8]}"
    )

    result = invoke_turn(message, graph=graph, thread_id=f"completed-correction-{message[:8]}")

    assert completed["registration_status"] == "registered"
    assert result["registration_result"] == completed["registration_result"]
    assert result["student_id"] == completed["student_id"]
    assert result["course_id"] == completed["course_id"]
    assert "cannot be changed" in result["messages"][-1].content
    assert "not changed" in result["messages"][-1].content
    assert len(registrations) == 1


def test_multiple_field_correction_preserves_untouched_student_id_and_course():
    calls = []
    graph = build_graph(
        {
            "Initial": DETAILS,
            "Actually, change my name to Asha Singh and score to 85%": {
                "student_name": "Asha Singh", "score": 85,
            },
        },
        checker_calls=calls,
    )

    pending = invoke_turn("Initial", graph=graph)
    corrected = invoke_turn(
        "Actually, change my name to Asha Singh and score to 85%", pending, graph
    )

    assert corrected["student_name"] == "Asha Singh"
    assert corrected["student_id"] == "1000"
    assert corrected["course_id"] == "C101"
    assert corrected["score"] == 85
    assert corrected["eligibility_result"].score == 85
    assert corrected["confirmation_status"] == "pending"


@pytest.mark.parametrize(
    "message",
    ["Register with a score of -1", "Register with score 100.1", "Register with score 150", "Register with a score of banana"],
)
def test_invalid_initial_scores_are_rejected_before_model_calls(message):
    calls = {"classifier": 0, "extractor": 0, "registrar": 0}

    def classifier(_message, _state):
        calls["classifier"] += 1
        return intent()

    def extractor(_message):
        calls["extractor"] += 1
        return StudentInformation()

    def registrar(**_details):
        calls["registrar"] += 1
        return {"registration_id": "never"}

    graph = build_collection_graph(
        extractor=extractor,
        intent_classifier=classifier,
        registrar=registrar,
    )

    state = invoke_turn(message, graph=graph)

    assert "0 to 100" in state["messages"][-1].content
    assert state["confirmation_fingerprint"] is None
    assert state["eligibility_result"] is None
    assert calls == {"classifier": 0, "extractor": 0, "registrar": 0}


@pytest.mark.parametrize("bad_score", ["-1", "100.1", "150", "banana"])
def test_invalid_score_during_pending_confirmation_revokes_old_approval(bad_score):
    registrations = []
    graph = build_graph({"Initial": DETAILS}, registrar_calls=registrations)
    pending = invoke_turn("Initial", graph=graph)

    rejected = invoke_turn(f"Actually, my score is {bad_score}", pending, graph)
    confirmation = invoke_turn("CONFIRM REGISTRATION", rejected, graph)

    assert rejected["confirmation_fingerprint"] is None
    assert rejected["confirmation_status"] == "not_requested"
    assert rejected["eligibility_result"] is None
    assert confirmation["registration_status"] == "not_started"
    assert registrations == []


def test_invalid_score_while_collecting_is_rejected_and_stays_pending():
    graph = build_graph({"Register Asha": {
        "student_name": "Asha Rao", "student_id": "1000", "course_id": "C101",
    }})

    awaiting = invoke_turn("Register Asha", graph=graph, thread_id="collect-score")
    rejected = invoke_turn("150", graph=graph, thread_id="collect-score")

    assert awaiting["missing_fields"] == ["score"]
    assert "0 to 100" in rejected["messages"][-1].content
    assert rejected["score"] is None
    assert rejected["confirmation_fingerprint"] is None
    assert rejected["registration_active"] is True


def test_greeting_does_not_start_registration_or_summarize_empty_history():
    graph = build_graph({})

    state = invoke_turn("hi", graph=graph)

    assert state["messages"][-1].content.startswith("Hi!")
    assert state["registration_active"] is False
    assert state["registration_status"] == "not_started"


def test_summary_preserves_pending_registration_confirmation():
    graph = build_graph({"Initial": DETAILS})
    pending = invoke_turn("Initial", graph=graph, thread_id="summary-registration")

    summary = invoke_turn("Summarize our conversation", graph=graph, thread_id="summary-registration")

    assert "Initial" in summary["messages"][-1].content
    assert summary["confirmation_status"] == "pending"
    assert summary["confirmation_fingerprint"] == pending["confirmation_fingerprint"]
    assert summary["registration_status"] == "not_started"


def test_concurrent_confirmation_for_one_thread_calls_registrar_once():
    registrations = []
    graph = build_graph({"Initial": DETAILS}, registrar_calls=registrations)
    invoke_turn("Initial", graph=graph, thread_id="concurrent-confirm")

    def confirm():
        return invoke_turn("CONFIRM REGISTRATION", graph=graph, thread_id="concurrent-confirm")

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _index: confirm(), range(2)))

    assert len(registrations) == 1
    assert all(result["registration_status"] == "registered" for result in results)
    assert all(result["registration_result"].registration_id == "REG-RELIABILITY" for result in results)


def test_invalid_registration_score_api_response_is_clear_and_fast():
    calls = {"classifier": 0, "extractor": 0}

    def classifier(_message, _state):
        calls["classifier"] += 1
        return intent()

    def extractor(_message):
        calls["extractor"] += 1
        return StudentInformation()

    app = create_app(graph=build_collection_graph(
        extractor=extractor,
        intent_classifier=classifier,
    ))
    with TestClient(app) as client:
        response = client.post(
            "/chat", json={"thread_id": "invalid-score-api", "message": "Register with score 150%"}
        )

    assert response.status_code == 200
    assert "0 to 100" in response.json()["reply"]
    assert calls == {"classifier": 0, "extractor": 0}
