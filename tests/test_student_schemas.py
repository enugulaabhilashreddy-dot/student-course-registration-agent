"""Tests for student Pydantic models."""

import math

import pytest
from pydantic import ValidationError

from app.schemas.student import StudentInformation, StudentRegistrationDetails


def test_student_information_allows_unprovided_fields():
    info = StudentInformation()

    assert info.student_name is None
    assert info.student_id is None
    assert info.course_id is None
    assert info.score is None


def test_student_information_accepts_partial_fields_and_strips_text():
    info = StudentInformation(student_name="  Asha Rao  ", score=72.5)

    assert info.student_name == "Asha Rao"
    assert info.score == 72.5
    assert info.student_id is None


def test_registration_details_requires_all_fields():
    with pytest.raises(ValidationError):
        StudentRegistrationDetails(student_name="Asha Rao")


@pytest.mark.parametrize("score", [0, 100, 0.0, 100.0])
def test_registration_details_accepts_score_boundaries(score):
    details = StudentRegistrationDetails(
        student_name="Asha Rao",
        student_id="S1001",
        course_id="C101",
        score=score,
    )

    assert details.score == score


@pytest.mark.parametrize("score", [-1, 101, math.nan, math.inf, -math.inf, True])
def test_student_models_reject_invalid_scores(score):
    with pytest.raises(ValidationError):
        StudentInformation(score=score)


@pytest.mark.parametrize("field", ["student_name", "student_id", "course_id"])
def test_student_information_rejects_blank_text(field):
    with pytest.raises(ValidationError):
        StudentInformation(**{field: "  "})


def test_student_information_rejects_unexpected_fields():
    with pytest.raises(ValidationError):
        StudentInformation(email="asha@example.com")
