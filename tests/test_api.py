"""HTTP API tests using a deterministic graph and fake registration tool."""

from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.agent.graph import build_collection_graph
from app.main import create_app
from app.schemas.intents import IntentAction, MessageAnalysis
from app.schemas.student import StudentInformation


def make_graph():
    """Build the real workflow with deterministic, side-effect-free dependencies."""
    responses = {
        "My name is Asha Rao": {"student_name": "Asha Rao"},
        "My student ID is S1001": {"student_id": "S1001"},
        "My score is 80": {"score": 80},
        "I want course C101": {"course_id": "C101"},
        "My name is Dev Shah": {"student_name": "Dev Shah"},
    }
    def classify(message, _state):
        if message == "List courses":
            return MessageAnalysis(
                actions=[IntentAction(
                    kind="course_list",
                    course_references=[],
                    list_scope="available",
                    student_id=None,
                    score=None,
                )],
                ambiguous=False,
            )
        return MessageAnalysis(
            actions=[IntentAction(
                kind="registration",
                course_references=[],
                list_scope=None,
                student_id=None,
                score=None,
            )],
            ambiguous=False,
        )

    return build_collection_graph(
        extractor=lambda message: StudentInformation.model_validate(responses.get(message, {})),
        eligibility_checker=lambda course_id, score: {
            "course_id": course_id,
            "score": score,
            "minimum_score": 60,
            "eligible": True,
            "reason": "Test eligibility result.",
        },
        registrar=lambda **details: {"registration_id": "REG-TEST", **details},
        intent_classifier=classify,
    )


def test_health_reports_initialized_application():
    with TestClient(create_app(graph=make_graph())) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_swagger_ui_documents_phase_10_endpoints():
    with TestClient(create_app(graph=make_graph())) as client:
        docs = client.get("/docs")
        schema = client.get("/openapi.json")

    assert docs.status_code == 200
    assert "swagger-ui" in docs.text.casefold()
    assert schema.status_code == 200
    assert "/chat" in schema.json()["paths"]
    assert "/conversation/{thread_id}" in schema.json()["paths"]
    assert "/health" in schema.json()["paths"]
    assert "/courses" in schema.json()["paths"]


def test_courses_endpoint_uses_available_course_tool(monkeypatch):
    courses = [
        {
            "course_id": "C101",
            "course_name": "Artificial Intelligence",
            "category": "Artificial Intelligence",
            "description": "AI foundations.",
            "minimum_score": 60,
            "available": True,
            "aliases": ["AI"],
        }
    ]
    monkeypatch.setattr("app.api.routes.get_available_courses", lambda: courses)

    with TestClient(create_app(graph=make_graph())) as client:
        response = client.get("/courses")

    assert response.status_code == 200
    assert response.json() == {
        "courses": [
            {
                "course_id": "C101",
                "course_name": "Artificial Intelligence",
                "category": "Artificial Intelligence",
                "description": "AI foundations.",
                "minimum_score": 60,
                "available": True,
            }
        ]
    }


def test_chat_course_inquiry_does_not_enter_registration_collection(monkeypatch):
    monkeypatch.setattr(
        "app.agent.inquiry_nodes.get_available_courses",
        lambda: [
            {
                "course_id": "C101",
                "course_name": "Artificial Intelligence",
                "category": "AI",
                "description": "AI foundations.",
                "minimum_score": 60,
                "available": True,
            }
        ],
    )

    with TestClient(create_app(graph=make_graph())) as client:
        response = client.post("/chat", json={"thread_id": "course-thread", "message": "List courses"})
        snapshot = client.get("/conversation/course-thread").json()

    assert response.status_code == 200
    assert "C101 — Artificial Intelligence" in response.json()["reply"]
    assert response.json()["student_information"]["student_name"] is None
    assert response.json()["confirmation_status"] == "not_requested"
    assert snapshot["registration_status"] == "not_started"


def test_chat_reuses_thread_id_and_preserves_collected_fields():
    with TestClient(create_app(graph=make_graph())) as client:
        first = client.post(
            "/chat",
            json={"thread_id": "asha-1", "message": "My name is Asha Rao"},
        )
        second = client.post(
            "/chat",
            json={"thread_id": "asha-1", "message": "My student ID is S1001"},
        )

    assert first.status_code == 200
    assert first.json()["student_information"]["student_name"] == "Asha Rao"
    assert second.status_code == 200
    assert second.json()["student_information"] == {
        "student_name": "Asha Rao",
        "student_id": "S1001",
        "course_id": None,
        "score": None,
    }
    assert second.json()["missing_fields"] == ["course_id", "score"]
    assert second.json()["reply"]


def test_conversation_endpoint_returns_checkpointed_messages_and_fields():
    with TestClient(create_app(graph=make_graph())) as client:
        client.post("/chat", json={"thread_id": "asha-1", "message": "My name is Asha Rao"})
        client.post("/chat", json={"thread_id": "asha-1", "message": "My score is 80"})
        response = client.get("/conversation/asha-1")

    assert response.status_code == 200
    body = response.json()
    assert body["thread_id"] == "asha-1"
    assert body["student_information"]["student_name"] == "Asha Rao"
    assert body["student_information"]["score"] == 80
    assert [message["role"] for message in body["messages"]] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]


def test_separate_thread_ids_are_isolated_through_http():
    with TestClient(create_app(graph=make_graph())) as client:
        client.post("/chat", json={"thread_id": "asha-1", "message": "My name is Asha Rao"})
        client.post("/chat", json={"thread_id": "dev-1", "message": "My name is Dev Shah"})
        asha = client.get("/conversation/asha-1").json()
        dev = client.get("/conversation/dev-1").json()

    assert asha["student_information"]["student_name"] == "Asha Rao"
    assert dev["student_information"]["student_name"] == "Dev Shah"
    assert all(message["content"] != "My name is Dev Shah" for message in asha["messages"])


def test_unknown_conversation_returns_not_found():
    with TestClient(create_app(graph=make_graph())) as client:
        response = client.get("/conversation/not-created")

    assert response.status_code == 404
    assert response.json()["detail"] == "Conversation not found."


def test_chat_rejects_blank_required_fields():
    with TestClient(create_app(graph=make_graph())) as client:
        response = client.post("/chat", json={"thread_id": "   ", "message": "hello"})
        missing_message = client.post("/chat", json={"thread_id": "thread-1", "message": "  "})

    assert response.status_code == 422
    assert missing_message.status_code == 422


def test_chat_maps_unexpected_graph_errors_to_generic_server_error():
    class FailingGraph:
        def get_state(self, *_args, **_kwargs):
            return SimpleNamespace(values={})

        def invoke(self, *_args, **_kwargs):
            raise RuntimeError("internal error details")

    with TestClient(create_app(graph=FailingGraph())) as client:
        response = client.post("/chat", json={"thread_id": "thread-1", "message": "Hello"})

    assert response.status_code == 500
    assert response.json()["detail"] == "The agent could not process this request."
    assert "internal error details" not in response.text
