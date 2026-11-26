"""Regression coverage for inquiry continuations and conversation context."""

from fastapi.testclient import TestClient

from app.agent.graph import build_collection_graph, invoke_turn
from app.agent.intent_classifier import classify_message_intent
from app.main import create_app
from app.schemas.intents import IntentAction, MessageAnalysis
from app.schemas.student import StudentInformation
from app.tools.course_tools import load_courses


def action(kind, references=(), *, score=None, scope=None):
    return IntentAction(
        kind=kind,
        course_references=list(references),
        list_scope=scope,
        student_id=None,
        score=score,
    )


def analysis(kind, references=(), *, score=None, scope=None):
    return MessageAnalysis(actions=[action(kind, references, score=score, scope=scope)], ambiguous=False)


def fake_model(_kind="clarification"):
    class Model:
        def invoke(self, _messages):
            return analysis(_kind).model_dump()

    return Model()


def make_graph(checker_calls):
    def classifier(message, _state):
        if message.casefold() in {"eligibility check", "i need an eligibility check", "i need eligibility check"}:
            return analysis("personal_eligibility")
        # The follow-up node must recover pending eligibility context even when
        # a fresh classifier would only return an ambiguous clarification.
        return analysis("clarification")

    return build_collection_graph(
        extractor=lambda _message: StudentInformation.model_validate({}),
        eligibility_checker=lambda course_id, score: checker_calls.append((course_id, score)) or {
            "course_id": course_id,
            "score": score,
            "minimum_score": 65,
            "eligible": score >= 65,
            "reason": "Test threshold check.",
        },
        registrar=lambda **details: {"registration_id": "TEST", **details},
        intent_classifier=classifier,
    )


def test_eligibility_intent_continues_with_course_name_and_score():
    calls = []
    graph = make_graph(calls)

    first = invoke_turn("eligibility check", graph=graph, thread_id="eligibility-name")
    course = invoke_turn("Machine Learning", graph=graph, thread_id="eligibility-name")
    result = invoke_turn("My score is 80%", graph=graph, thread_id="eligibility-name")

    assert "course ID" in first["messages"][-1].content
    assert "score" in course["messages"][-1].content
    assert result["eligibility_inquiry_results"][0].course_id == "C102"
    assert calls == [("C102", 80)]


def test_eligibility_intent_continues_with_course_id_across_api_requests():
    calls = []
    app = create_app(graph=make_graph(calls))
    with TestClient(app) as client:
        first = client.post("/chat", json={"thread_id": "eligibility-id", "message": "I need an eligibility check"})
        course = client.post("/chat", json={"thread_id": "eligibility-id", "message": "C102"})
        result = client.post("/chat", json={"thread_id": "eligibility-id", "message": "80%"})

    assert first.status_code == course.status_code == result.status_code == 200
    assert "score" in course.json()["reply"]
    assert "eligible" in result.json()["reply"]
    assert calls == [("C102", 80)]


def test_pending_course_can_be_corrected_and_confirmed_naturally():
    calls = []
    graph = make_graph(calls)

    invoke_turn("eligibility check", graph=graph, thread_id="course-correction")
    invoke_turn("Machine Learning", graph=graph, thread_id="course-correction")
    corrected = invoke_turn("No, I meant Deep Learning", graph=graph, thread_id="course-correction")
    confirmed = invoke_turn("Yes, correct", graph=graph, thread_id="course-correction")
    result = invoke_turn("score 75", graph=graph, thread_id="course-correction")

    assert "score" in corrected["messages"][-1].content
    assert "score" in confirmed["messages"][-1].content
    assert result["eligibility_inquiry_results"][0].course_id == "C103"
    assert calls == [("C103", 75)]


def test_summary_uses_prior_history_without_clearing_pending_inquiry():
    calls = []
    graph = make_graph(calls)

    invoke_turn("eligibility check", graph=graph, thread_id="summary-thread")
    invoke_turn("Machine Learning", graph=graph, thread_id="summary-thread")
    summary = invoke_turn("summarize previous conversation", graph=graph, thread_id="summary-thread")
    next_turn = invoke_turn("80%", graph=graph, thread_id="summary-thread")

    assert "eligibility check" in summary["messages"][-1].content.lower()
    assert summary["active_inquiry"] == "personal_eligibility"
    assert "eligible" in next_turn["messages"][-1].content
    assert calls == [("C102", 80)]


def test_distinct_threads_do_not_share_pending_eligibility_context():
    calls = []
    graph = make_graph(calls)

    invoke_turn("eligibility check", graph=graph, thread_id="pending-a")
    unrelated = invoke_turn("Machine Learning", graph=graph, thread_id="pending-b")
    pending = invoke_turn("Machine Learning", graph=graph, thread_id="pending-a")

    assert unrelated["active_inquiry"] is None
    assert pending["active_inquiry"] == "personal_eligibility"
    assert "score" in pending["messages"][-1].content


def test_broad_course_information_and_course_list_are_deterministic_inquiry():
    for message in ("I want course information", "give me the courses first"):
        result = classify_message_intent(
            message,
            {"registration_active": False, "active_inquiry": None, "last_inquired_course_ids": []},
            structured_model=fake_model(),
        )
        assert any(item.kind == "course_list" for item in result.actions)

    result = classify_message_intent(
        "eligibility check",
        {"registration_active": False, "active_inquiry": None, "last_inquired_course_ids": []},
        structured_model=fake_model(),
    )
    assert any(item.kind == "personal_eligibility" for item in result.actions)


def test_course_information_and_nlp_details_do_not_start_registration():
    graph = build_collection_graph(
        intent_classifier=lambda message, state: classify_message_intent(
            message, state, structured_model=fake_model()
        ),
        extractor=lambda _message: StudentInformation.model_validate({}),
        registrar=lambda **details: {"registration_id": "TEST", **details},
    )

    listing = invoke_turn("I want course information", graph=graph)
    details = invoke_turn("Tell me about NLP", graph=graph)

    assert "courses:" in listing["messages"][-1].content.lower()
    assert "Natural Language Processing" in details["messages"][-1].content
    assert listing["registration_active"] is False
    assert details["registration_active"] is False


def test_registration_confirmation_still_requires_explicit_confirmation():
    calls = []
    graph = make_graph(calls)
    state = invoke_turn("eligibility check", graph=graph)
    result = invoke_turn("yes", state, graph)

    assert result["registration_status"] == "not_started"
    assert calls == []
