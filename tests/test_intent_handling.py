"""Systematic tests for course inquiry, eligibility, and intent safety."""

from itertools import combinations

import pytest

from app.agent.graph import build_collection_graph, invoke_turn
from app.agent.intent_classifier import classify_message_intent
from app.schemas.intents import IntentAction, MessageAnalysis
from app.schemas.student import StudentInformation
from app.tools.course_tools import CourseRecord, find_course_references_in_text, load_courses, resolve_course_reference
from app.tools.eligibility_tools import check_course_eligibility

COURSES = load_courses()


def action(
    kind,
    references=(),
    *,
    scope=None,
    student_id=None,
    score=None,
):
    """Construct every required action field for deterministic classifier tests."""
    return IntentAction(
        kind=kind,
        course_references=list(references),
        list_scope=scope,
        student_id=student_id,
        score=score,
    )


def analysis(*actions, ambiguous=False):
    return MessageAnalysis(actions=list(actions), ambiguous=ambiguous)


def make_graph(
    classifications,
    *,
    extractor=None,
    eligibility_checker=None,
    status_checker=None,
    identity_verifier=None,
    registrar=None,
    course_loader=load_courses,
    available_courses_loader=None,
):
    """Build the actual graph with injected classifier and side-effect adapters."""
    def classify(message, state):
        return classifications.get(message, analysis(action("clarification", []), ambiguous=True))

    return build_collection_graph(
        extractor=extractor or (lambda _message: StudentInformation.model_validate({})),
        eligibility_checker=eligibility_checker or (
            lambda course_id, score: check_course_eligibility(course_id, score)
        ),
        registrar=registrar or (lambda **details: {"registration_id": "REG-FAKE", **details}),
        intent_classifier=classify,
        status_checker=status_checker or (
            lambda student_id, course_id: {
                "student_id": student_id,
                "course_id": course_id,
                "registered": False,
            }
        ),
        identity_verifier=identity_verifier or (lambda _student_id, _state: False),
        course_loader=course_loader,
        available_courses_loader=available_courses_loader or (
            lambda: [course for course in course_loader() if course["available"]]
        ),
    )


def temp_course(course_id="C900", *, alias=None, available=True, minimum_score=55):
    """Create a course record for collision and catalogue mutation tests."""
    record = CourseRecord(
        course_id=course_id,
        course_name=f"Course {course_id}",
        category="Test category",
        description="Temporary catalogue entry.",
        minimum_score=minimum_score,
        available=available,
    )
    if alias:
        record["aliases"] = [alias]
    return record


def test_list_and_count_use_all_configured_courses_dynamically():
    rows = load_courses()
    graph = make_graph(
        {
            "Show available courses": analysis(action("course_list", scope="available")),
            "Count every course": analysis(action("course_count", scope="all")),
        }
    )

    listed = invoke_turn("Show available courses", graph=graph)
    counted = invoke_turn("Count every course", graph=graph)

    reply = listed["messages"][-1].content
    assert "Available courses:" in reply
    for course in rows:
        if course["available"]:
            assert course["course_id"] in reply
            assert course["course_name"] in reply
    assert f"{len(rows)} courses" in counted["messages"][-1].content
    assert listed["student_name"] is None
    assert listed["registration_active"] is False


def test_course_listing_handles_available_tool_failure_without_registration():
    graph = make_graph(
        {"Show available courses": analysis(action("course_list", scope="available"))},
        available_courses_loader=lambda: (_ for _ in ()).throw(OSError("catalogue unavailable")),
    )

    state = invoke_turn("Show available courses", graph=graph)

    assert "could not retrieve the course list" in state["messages"][-1].content
    assert state["registration_active"] is False


@pytest.mark.parametrize("course", COURSES, ids=lambda course: course["course_id"])
def test_course_details_are_taken_from_each_configured_record(course):
    graph = make_graph(
        {f"Describe {course['course_id']}": analysis(action("course_details", [course["course_id"]]))}
    )

    state = invoke_turn(f"Describe {course['course_id']}", graph=graph)
    reply = state["messages"][-1].content

    assert course["course_name"] in reply
    assert course["description"] in reply
    assert course["category"] in reply
    assert f"{course['minimum_score']}%" in reply
    assert ("Availability: available" if course["available"] else "Availability: not currently available") in reply


@pytest.mark.parametrize("course", COURSES, ids=lambda course: course["course_id"])
def test_minimum_score_requirement_is_distinct_from_personal_eligibility(course):
    checker_calls = []

    def checker(course_id, score):
        checker_calls.append((course_id, score))
        return check_course_eligibility(course_id, score)

    graph = make_graph(
        {f"What are the eligibility requirements for {course['course_id']}?": analysis(
            action("minimum_score", [course["course_id"]])
        )},
        eligibility_checker=checker,
    )

    state = invoke_turn(
        f"What are the eligibility requirements for {course['course_id']}?",
        graph=graph,
    )

    assert f"minimum score of {course['minimum_score']}%" in state["messages"][-1].content
    assert "you are eligible" not in state["messages"][-1].content
    assert checker_calls == []
    assert state["student_name"] is None


@pytest.mark.parametrize("course", COURSES, ids=lambda course: course["course_id"])
def test_availability_inquiry_uses_each_course_record(course):
    graph = make_graph(
        {f"Is {course['course_id']} available?": analysis(action("availability", [course["course_id"]]))}
    )

    state = invoke_turn(f"Is {course['course_id']} available?", graph=graph)

    expected = "is available" if course["available"] else "is not currently available"
    assert expected in state["messages"][-1].content


@pytest.mark.parametrize(
    ("first", "second"),
    list(combinations(COURSES, 2)),
    ids=[f"{first['course_id']}-{second['course_id']}" for first, second in combinations(COURSES, 2)],
)
def test_course_comparisons_use_catalogue_values(first, second):
    message = f"Compare {first['course_id']} and {second['course_id']}"
    graph = make_graph({message: analysis(action("course_comparison", [first["course_id"], second["course_id"]]))})

    state = invoke_turn(message, graph=graph)
    reply = state["messages"][-1].content

    assert first["course_name"] in reply
    assert second["course_name"] in reply
    assert f"{first['minimum_score']}%" in reply
    assert f"{second['minimum_score']}%" in reply


@pytest.mark.parametrize(
    ("course", "alias"),
    [
        (course, alias)
        for course in COURSES
        for alias in course.get("aliases", [])
    ],
    ids=[f"{course['course_id']}-{alias}" for course in COURSES for alias in course.get("aliases", [])],
)
def test_every_configured_alias_resolves_to_its_course(course, alias):
    matches = resolve_course_reference(alias, COURSES)
    textual_matches = find_course_references_in_text(f"Tell me about {alias}", COURSES)

    assert [item["course_id"] for item in matches] == [course["course_id"]]
    assert [item["course_id"] for item in textual_matches] == [course["course_id"]]


def test_alias_collision_returns_multiple_candidates_for_clarification():
    catalogue = [temp_course("C901", alias="NLP"), temp_course("C902", alias="NLP")]
    graph = make_graph(
        {"Tell me about NLP": analysis(action("course_details", ["NLP"]))},
        course_loader=lambda: catalogue,
    )

    state = invoke_turn("Tell me about NLP", graph=graph)

    assert "Which course do you mean?" in state["messages"][-1].content
    assert "C901" in state["messages"][-1].content
    assert "C902" in state["messages"][-1].content


@pytest.mark.parametrize("course", COURSES, ids=lambda course: course["course_id"])
def test_personal_eligibility_calls_existing_tool_at_configured_threshold(course):
    calls = []

    def checker(course_id, score):
        calls.append((course_id, score))
        return check_course_eligibility(course_id, score)

    message = f"Am I eligible for {course['course_id']} with score {course['minimum_score']}?"
    graph = make_graph(
        {message: analysis(action("personal_eligibility", [course["course_id"]], score=course["minimum_score"]))},
        eligibility_checker=checker,
    )

    state = invoke_turn(message, graph=graph)

    assert calls == [(course["course_id"], course["minimum_score"])]
    assert "you are eligible" in state["messages"][-1].content
    assert state["eligibility_result"] is None
    assert state["eligibility_inquiry_results"][0].eligible is True


def test_personal_eligibility_inquiry_collects_score_without_registration_fields():
    calls = []

    def checker(course_id, score):
        calls.append((course_id, score))
        return check_course_eligibility(course_id, score)

    graph = make_graph(
        {
            "Am I eligible for C104?": analysis(action("personal_eligibility", ["C104"])),
            "65": analysis(action("personal_eligibility", [], score=65)),
        },
        eligibility_checker=checker,
    )

    first = invoke_turn("Am I eligible for C104?", graph=graph)
    second = invoke_turn("65", first, graph)

    assert "score as a percentage" in first["messages"][-1].content
    assert calls == [("C104", 65)]
    assert second["eligibility_inquiry_results"][0].eligible is True
    assert second["student_name"] is None
    assert second["registration_active"] is False


def test_registration_status_inquiry_collects_student_id_then_uses_status_tool():
    status_calls = []

    def status_checker(student_id, course_id):
        status_calls.append((student_id, course_id))
        return {"student_id": student_id, "course_id": course_id, "registered": True}

    graph = make_graph(
        {
            "Did I register for C101?": analysis(action("registration_status", ["C101"])),
            "S1001": analysis(action("registration_status", [], student_id="S1001")),
        },
        status_checker=status_checker,
        identity_verifier=lambda _student_id, _state: True,
    )

    first = invoke_turn("Did I register for C101?", graph=graph)
    second = invoke_turn("S1001", first, graph)

    assert "student ID" in first["messages"][-1].content
    assert status_calls == [("S1001", "C101")]
    assert second["registration_lookup_results"][0].registered is True
    assert second["student_name"] is None
    assert second["registration_active"] is False


def test_registration_status_lookup_fails_closed_without_identity_verification():
    status_calls = []
    graph = make_graph(
        {"Check C101 for S1001": analysis(action("registration_status", ["C101"], student_id="S1001"))},
        status_checker=lambda student_id, course_id: status_calls.append((student_id, course_id)),
    )

    result = invoke_turn("Check C101 for S1001", graph=graph)

    assert "can't verify identity" in result["messages"][-1].content
    assert status_calls == []
    assert result["registration_lookup_results"] == []


def test_mixed_course_count_and_requirement_questions_are_both_answered():
    graph = make_graph(
        {
            "How many courses are there and what is C103's minimum score?": analysis(
                action("course_count", [], scope="all"),
                action("minimum_score", ["C103"]),
            )
        }
    )

    state = invoke_turn("How many courses are there and what is C103's minimum score?", graph=graph)
    reply = state["messages"][-1].content

    assert f"{len(COURSES)} courses" in reply
    course = next(item for item in COURSES if item["course_id"] == "C103")
    assert f"minimum score of {course['minimum_score']}%" in reply


def test_mixed_course_fact_and_personal_eligibility_use_both_data_paths():
    calls = []

    def checker(course_id, score):
        calls.append((course_id, score))
        return check_course_eligibility(course_id, score)

    message = "Tell me about C101 and am I eligible with 80%?"
    graph = make_graph(
        {
            message: analysis(
                action("course_details", ["C101"]),
                action("personal_eligibility", ["C101"], score=80),
            )
        },
        eligibility_checker=checker,
    )

    state = invoke_turn(message, graph=graph)
    reply = state["messages"][-1].content

    assert "Artificial Intelligence" in reply
    assert "you are eligible" in reply
    assert calls == [("C101", 80)]


def test_unknown_course_details_are_not_invented_and_unknown_eligibility_uses_tool():
    unknown = "C999"
    checker_calls = []

    def checker(course_id, score):
        checker_calls.append((course_id, score))
        return check_course_eligibility(course_id, score)

    graph = make_graph(
        {
            "Describe C999": analysis(action("course_details", [unknown])),
            "Am I eligible for C999 with 80%?": analysis(action("personal_eligibility", [unknown], score=80)),
        },
        eligibility_checker=checker,
    )

    details = invoke_turn("Describe C999", graph=graph)
    eligibility = invoke_turn("Am I eligible for C999 with 80%?", graph=graph)

    assert "could not find C999" in details["messages"][-1].content
    assert "does not exist" in eligibility["messages"][-1].content
    assert checker_calls == [("C999", 80)]


def test_ambiguous_message_clarifies_without_starting_collection():
    extractor_calls = []
    graph = make_graph(
        {"Tell me about it": analysis(action("clarification", []), ambiguous=True)},
        extractor=lambda message: extractor_calls.append(message) or StudentInformation.model_validate({}),
    )

    state = invoke_turn("Tell me about it", graph=graph)

    assert "clarify" in state["messages"][-1].content.lower()
    assert extractor_calls == []
    assert state["registration_active"] is False


def test_alias_registration_resolves_course_and_uses_existing_registration_workflow():
    details = {
        "student_name": "Asha Rao",
        "student_id": "S1001",
        "score": 80,
    }
    graph = make_graph(
        {"Register me for NLP": analysis(action("registration", ["NLP"]))},
        extractor=lambda _message: StudentInformation.model_validate(details),
    )

    state = invoke_turn("Register me for NLP", graph=graph)

    assert state["course_id"] == "C104"
    assert state["registration_active"] is True
    assert state["confirmation_status"] == "pending"


def test_model_misclassification_is_corrected_for_requirement_and_personal_questions():
    class MisclassifyingModel:
        def __init__(self, message):
            self.message = message

        def invoke(self, _messages):
            return analysis(action("registration", ["C101"])).model_dump()

    state = {"registration_active": False, "active_inquiry": None, "last_inquired_course_ids": []}
    requirement = classify_message_intent(
        "What are the eligibility requirements for C101?",
        state,
        structured_model=MisclassifyingModel("requirements"),
    )
    personal = classify_message_intent(
        "Am I eligible for C101 with score 80?",
        state,
        structured_model=MisclassifyingModel("personal"),
    )

    assert [item.kind for item in requirement.actions] == ["minimum_score"]
    assert [item.kind for item in personal.actions] == ["personal_eligibility"]
    assert personal.actions[0].score == 80


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("What score do I need for C101?", "minimum_score"),
        ("How can I sign up for C101?", "registration"),
    ],
)
def test_natural_language_variations_route_to_the_intended_action(message, expected):
    class MisclassifyingModel:
        def invoke(self, _messages):
            return analysis(action("registration", ["C101"])).model_dump()

    result = classify_message_intent(
        message,
        {"registration_active": False, "active_inquiry": None, "last_inquired_course_ids": []},
        structured_model=MisclassifyingModel(),
    )

    assert expected in [item.kind for item in result.actions]
    if expected == "minimum_score":
        assert "registration" not in [item.kind for item in result.actions]


def test_explicit_mixed_course_inquiry_and_registration_keeps_both_actions():
    class MisclassifyingModel:
        def invoke(self, _messages):
            return analysis(action("registration", ["C101"]), action("course_list", scope="all")).model_dump()

    result = classify_message_intent(
        "List all courses and register me for C101",
        {"registration_active": False, "active_inquiry": None, "last_inquired_course_ids": []},
        structured_model=MisclassifyingModel(),
    )

    assert {item.kind for item in result.actions} == {"registration", "course_list"}


def test_explicit_mixed_personal_eligibility_and_registration_keeps_both_actions():
    class MisclassifyingModel:
        def invoke(self, _messages):
            return analysis(action("registration", ["C101"])).model_dump()

    result = classify_message_intent(
        "Check if I am eligible for C101 with 80% and register me for it",
        {"registration_active": False, "active_inquiry": None, "last_inquired_course_ids": []},
        structured_model=MisclassifyingModel(),
    )

    assert {item.kind for item in result.actions} == {"registration", "personal_eligibility"}
    assert next(item for item in result.actions if item.kind == "personal_eligibility").score == 80


def test_unmentioned_model_course_reference_prompts_clarification_instead_of_inventing():
    message = "Tell me about the course"
    graph = make_graph(
        {message: analysis(action("course_details", ["C105"]))},
    )

    state = invoke_turn(message, graph=graph)
    reply = state["messages"][-1].content

    assert "could not verify" in reply
    assert "Generative AI" not in reply


def test_structured_classifier_prompt_includes_live_aliases_and_preserves_actions():
    class FakeStructuredModel:
        def invoke(self, messages):
            prompt = messages[1].content
            assert "C104" in prompt
            assert "aliases=NLP" in prompt
            return analysis(
                action("course_count", [], scope="available"),
                action("minimum_score", ["NLP"]),
            ).model_dump()

    result = classify_message_intent(
        "How many courses are open and what is NLP's threshold?",
        {"registration_active": False, "active_inquiry": None, "last_inquired_course_ids": []},
        structured_model=FakeStructuredModel(),
    )

    assert [item.kind for item in result.actions] == ["course_count", "minimum_score"]
