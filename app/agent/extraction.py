"""Structured extraction of explicitly stated student details from a message."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.agent.model_factory import StructuredOutputMethod, create_chat_model, load_model_settings
from app.schemas.student import StudentInformation

EXTRACTION_SYSTEM_PROMPT = """Extract student registration fields from the latest user message.
Return only fields that the user explicitly states or clearly corrects.
For every field not stated in this message, return null. Do not infer or invent
student details from conversation context. A correction supplies a replacement
value for the named field. Represent scores as numbers from the stated
percentage; do not rescale or guess. If the message is ambiguous, leave the
ambiguous field null. Return all schema fields, using null for missing values."""


class ExtractionError(RuntimeError):
    """Raised when structured extraction or validation cannot be completed."""


class ExtractedStudentFields(BaseModel):
    """Provider-facing nullable output shape, kept simple for JSON Schema APIs."""

    model_config = ConfigDict(extra="forbid")

    student_name: str | None = Field(description="Name explicitly provided or corrected by the user.")
    student_id: str | int | None = Field(description="Student ID explicitly provided or corrected by the user.")
    course_id: str | None = Field(description="Course ID explicitly provided or corrected by the user.")
    score: float | None = Field(description="Percentage score explicitly provided or corrected by the user.")


def _build_structured_model(
    model: Any,
    method: StructuredOutputMethod,
) -> Runnable[Any, ExtractedStudentFields]:
    """Bind the extraction schema using the configured output mechanism."""
    options: dict[str, Any] = {"method": method}
    if method != "json_mode":
        options["strict"] = True
    return model.with_structured_output(ExtractedStudentFields, **options)


def extract_student_information(
    message: str,
    structured_model: Runnable[Any, Any] | None = None,
) -> StudentInformation:
    """Extract and Pydantic-validate explicitly stated student fields.

    ``structured_model`` can be injected for tests. Production calls use the
    configured endpoint and structured-output method from the environment.
    """
    if not isinstance(message, str) or not message.strip():
        raise ValueError("message must be a non-empty string.")

    if structured_model is None:
        settings = load_model_settings()
        structured_model = _build_structured_model(
            create_chat_model(),
            settings.structured_output_method,
        )

    prompt_messages = [
        SystemMessage(content=EXTRACTION_SYSTEM_PROMPT),
        HumanMessage(content=message.strip()),
    ]
    try:
        extracted = structured_model.invoke(prompt_messages)
        if isinstance(extracted, ExtractedStudentFields):
            extracted_values = extracted.model_dump()
        else:
            extracted_values = ExtractedStudentFields.model_validate(extracted).model_dump()
        student_id = extracted_values.get("student_id")
        if isinstance(student_id, int) and not isinstance(student_id, bool):
            extracted_values["student_id"] = str(student_id)
        return StudentInformation.model_validate(extracted_values)
    except ValidationError as error:
        raise ExtractionError(f"Extracted student fields failed validation: {error}") from error
    except Exception as error:
        raise ExtractionError(f"Could not extract student fields: {error}") from error
