"""Tests for course eligibility checks."""

import json

import pytest

from app.tools.eligibility_tools import check_course_eligibility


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


@pytest.mark.parametrize(
    ("score", "eligible"),
    [(59, False), (60, True), (61, True)],
)
def test_eligibility_uses_configured_threshold(tmp_path, score, eligible):
    path = write_courses(tmp_path / "courses.json", [course(minimum_score=60)])

    result = check_course_eligibility("C101", score, path)

    assert result["eligible"] is eligible
    assert result["minimum_score"] == 60
    assert result["reason"]


def test_eligibility_rejects_unknown_course(tmp_path):
    path = write_courses(tmp_path / "courses.json", [course()])

    result = check_course_eligibility("C999", 80, path)

    assert result["eligible"] is False
    assert result["minimum_score"] is None
    assert "does not exist" in result["reason"]


def test_eligibility_rejects_unavailable_course(tmp_path):
    path = write_courses(tmp_path / "courses.json", [course(available=False)])

    result = check_course_eligibility("C101", 80, path)

    assert result["eligible"] is False
    assert "not available" in result["reason"]


@pytest.mark.parametrize("score", [-1, 101, 10**1000, float("nan"), float("inf")])
def test_eligibility_rejects_out_of_range_or_non_finite_scores(tmp_path, score):
    path = write_courses(tmp_path / "courses.json", [course()])

    with pytest.raises(ValueError, match="between 0 and 100"):
        check_course_eligibility("C101", score, path)


@pytest.mark.parametrize("score", [0, 100, 0.0, 100.0])
def test_eligibility_accepts_score_boundaries(tmp_path, score):
    path = write_courses(tmp_path / "courses.json", [course(minimum_score=0)])

    result = check_course_eligibility("C101", score, path)

    assert result["eligible"] is True


def test_eligibility_rejects_boolean_score(tmp_path):
    path = write_courses(tmp_path / "courses.json", [course()])

    with pytest.raises(ValueError, match="must be a number"):
        check_course_eligibility("C101", True, path)
