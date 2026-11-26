"""Tests for structured student field extraction without live API calls."""

from unittest.mock import Mock

import pytest

from app.agent.extraction import (
    EXTRACTION_SYSTEM_PROMPT,
    ExtractedStudentFields,
    ExtractionError,
    _build_structured_model,
    extract_student_information,
)
from app.schemas.student import StudentInformation


class StubStructuredModel:
    """Return a configured extraction result and retain the latest prompt."""

    def __init__(self, result):
        self.result = result
        self.messages = None

    def invoke(self, messages):
        self.messages = messages
        return self.result


def test_extracts_partial_details_and_leaves_missing_values_unset():
    model = StubStructuredModel(
        ExtractedStudentFields(
            student_name="Asha Rao",
            student_id=None,
            course_id=None,
            score=80,
        )
    )

    result = extract_student_information("My name is Asha Rao and my score is 80%", model)

    assert result == StudentInformation(student_name="Asha Rao", score=80)
    assert EXTRACTION_SYSTEM_PROMPT in model.messages[0].content
    assert model.messages[1].content == "My name is Asha Rao and my score is 80%"


def test_extracts_complete_information():
    model = StubStructuredModel(
        {
            "student_name": "Asha Rao",
            "student_id": "S1001",
            "course_id": "C101",
            "score": 80,
        }
    )

    result = extract_student_information("Register Asha Rao, ID S1001, for C101 with 80%", model)

    assert result == StudentInformation(
        student_name="Asha Rao",
        student_id="S1001",
        course_id="C101",
        score=80,
    )


def test_numeric_student_id_from_model_is_normalized_to_text():
    model = StubStructuredModel(
        {"student_name": None, "student_id": 1000, "course_id": None, "score": None}
    )

    result = extract_student_information("Register with student ID 1000", model)

    assert result.student_id == "1000"


def test_ambiguous_or_unmentioned_fields_remain_none():
    model = StubStructuredModel(
        {"student_name": None, "student_id": None, "course_id": "C101", "score": None}
    )

    result = extract_student_information("I am considering the AI course", model)

    assert result.course_id == "C101"
    assert result.student_name is None
    assert result.student_id is None
    assert result.score is None


def test_corrected_field_is_returned_as_replacement_value():
    model = StubStructuredModel(
        {"student_name": None, "student_id": None, "course_id": None, "score": 85}
    )

    result = extract_student_information("Actually, my score is 85%", model)

    assert result.score == 85
    assert result.student_name is None


def test_invalid_extracted_score_is_rejected_by_phase_four_schema():
    model = StubStructuredModel(
        {"student_name": None, "student_id": None, "course_id": None, "score": 150}
    )

    with pytest.raises(ExtractionError, match="failed validation"):
        extract_student_information("My score is 150%", model)


def test_missing_or_extra_model_fields_fail_closed():
    model = StubStructuredModel({"unexpected": "value"})

    with pytest.raises(ExtractionError, match="validation"):
        extract_student_information("My name is Asha", model)


def test_empty_message_is_rejected_before_model_call():
    model = StubStructuredModel({})

    with pytest.raises(ValueError, match="non-empty"):
        extract_student_information("  ", model)
    assert model.messages is None


def test_schema_validation_error_is_wrapped():
    model = StubStructuredModel(
        {"student_name": 42, "student_id": None, "course_id": None, "score": None}
    )

    with pytest.raises(ExtractionError):
        extract_student_information("My name is Asha", model)


@pytest.mark.parametrize(
    ("method", "expected_options"),
    [
        ("json_schema", {"method": "json_schema", "strict": True}),
        ("function_calling", {"method": "function_calling", "strict": True}),
        ("json_mode", {"method": "json_mode"}),
    ],
)
def test_structured_model_uses_explicit_configured_method(method, expected_options):
    model = Mock()

    _build_structured_model(model, method)

    model.with_structured_output.assert_called_once_with(ExtractedStudentFields, **expected_options)
