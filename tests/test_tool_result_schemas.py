"""Tests for structured tool result models."""

import pytest
from pydantic import ValidationError

from app.schemas.tool_results import EligibilityResult, RegistrationResult


def test_eligibility_result_accepts_phase_three_tool_shape():
    result = EligibilityResult(
        course_id="C101",
        score=60,
        minimum_score=60,
        eligible=True,
        reason="Score meets the threshold.",
    )

    assert result.model_dump() == {
        "course_id": "C101",
        "score": 60,
        "minimum_score": 60,
        "eligible": True,
        "reason": "Score meets the threshold.",
    }


def test_registration_result_accepts_phase_three_tool_shape():
    result = RegistrationResult(
        registration_id="r-123",
        student_name="Asha Rao",
        student_id="S1001",
        course_id="C101",
        score=80,
    )

    assert result.registration_id == "r-123"
    assert result.score == 80


@pytest.mark.parametrize("score", [-1, 101, True])
def test_tool_results_reject_invalid_scores(score):
    with pytest.raises(ValidationError):
        EligibilityResult(
            course_id="C101",
            score=score,
            minimum_score=60,
            eligible=False,
            reason="Invalid score.",
        )


def test_eligibility_result_allows_unknown_course_threshold():
    result = EligibilityResult(
        course_id="C999",
        score=80,
        minimum_score=None,
        eligible=False,
        reason="Course does not exist.",
    )

    assert result.minimum_score is None
