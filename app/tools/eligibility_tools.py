"""Course eligibility checks based on thresholds in the course catalogue."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TypedDict

from app.tools.course_tools import load_courses


class EligibilityResult(TypedDict):
    """Structured outcome of a course eligibility check."""

    course_id: str
    score: int | float
    minimum_score: int | None
    eligible: bool
    reason: str


def check_course_eligibility(
    course_id: str,
    student_score: int | float,
    courses_path: Path | None = None,
) -> EligibilityResult:
    """Check a score against the configured threshold for an available course.

    Invalid score values raise ``ValueError``. Unknown or unavailable courses
    return an ineligible result with an explanatory reason.
    """
    if not isinstance(course_id, str) or not course_id.strip():
        raise ValueError("course_id must be a non-empty string.")
    if isinstance(student_score, bool) or not isinstance(student_score, (int, float)):
        raise ValueError("student_score must be a number between 0 and 100.")
    if not 0 <= student_score <= 100:
        raise ValueError("student_score must be between 0 and 100 inclusive.")
    if isinstance(student_score, float) and not math.isfinite(student_score):
        raise ValueError("student_score must be between 0 and 100 inclusive.")

    normalized_course_id = course_id.strip().casefold()
    course = next(
        (
            item
            for item in load_courses(courses_path)
            if item["course_id"].casefold() == normalized_course_id
        ),
        None,
    )
    if course is None:
        return EligibilityResult(
            course_id=course_id,
            score=student_score,
            minimum_score=None,
            eligible=False,
            reason=f"Course {course_id} does not exist.",
        )
    if not course["available"]:
        return EligibilityResult(
            course_id=course["course_id"],
            score=student_score,
            minimum_score=course["minimum_score"],
            eligible=False,
            reason=f"Course {course['course_id']} is not available.",
        )

    threshold = course["minimum_score"]
    eligible = student_score >= threshold
    if eligible:
        reason = f"Score {student_score:g} meets the minimum score of {threshold}."
    else:
        reason = f"Score {student_score:g} is below the minimum score of {threshold}."
    return EligibilityResult(
        course_id=course["course_id"],
        score=student_score,
        minimum_score=threshold,
        eligible=eligible,
        reason=reason,
    )
