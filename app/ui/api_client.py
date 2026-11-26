"""Small HTTP client for the existing Student Course Registration API."""

from __future__ import annotations

import os
from typing import Any
from urllib.parse import quote

import httpx
from dotenv import load_dotenv


class ApiClientError(RuntimeError):
    """Raised when the FastAPI service cannot fulfill a UI request."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class AgentApiClient:
    """Typed-purpose HTTP wrapper around the FastAPI endpoints used by Streamlit."""

    def __init__(
        self,
        base_url: str,
        *,
        # Covers two sequential model stages at 30s × (initial + two retries).
        timeout: float = 190.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("base_url must be a non-empty URL.")
        self.base_url = base_url.strip().rstrip("/")
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=timeout,
            transport=transport,
        )

    @classmethod
    def from_environment(cls) -> AgentApiClient:
        """Create a client using FASTAPI_BASE_URL from the environment or .env."""
        load_dotenv()
        base_url = os.getenv("FASTAPI_BASE_URL", "http://127.0.0.1:8000")
        return cls(base_url)

    def health(self) -> dict[str, Any]:
        """Return the API health response."""
        return self._request("GET", "/health")

    def get_courses(self) -> list[dict[str, Any]]:
        """Return available course summaries from the API."""
        payload = self._request("GET", "/courses")
        courses = payload.get("courses")
        if not isinstance(courses, list):
            raise ApiClientError("The API returned an invalid course list.")
        return courses

    def send_message(self, thread_id: str, message: str) -> dict[str, Any]:
        """Submit one chat message under the given conversation thread."""
        return self._request(
            "POST",
            "/chat",
            json={"thread_id": thread_id, "message": message},
        )

    def get_conversation(self, thread_id: str) -> dict[str, Any] | None:
        """Fetch a conversation; return None when the thread has not been saved."""
        safe_thread_id = quote(thread_id, safe="")
        try:
            return self._request("GET", f"/conversation/{safe_thread_id}")
        except ApiClientError as error:
            if error.status_code == 404:
                return None
            raise

    def close(self) -> None:
        """Close the underlying HTTP connection pool."""
        self._client.close()

    def _request(
        self,
        method: str,
        path: str,
        *,
        json: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Perform a request and convert transport or API failures to one error type."""
        try:
            response = self._client.request(method, path, json=json)
        except httpx.TimeoutException as error:
            raise ApiClientError("The API request timed out. Please try again.") from error
        except httpx.RequestError as error:
            raise ApiClientError(
                "Could not connect to the agent API. Check that FastAPI is running."
            ) from error

        try:
            payload = response.json()
        except ValueError:
            payload = {}

        if response.is_error:
            detail = payload.get("detail") if isinstance(payload, dict) else None
            message = detail if isinstance(detail, str) else "The agent API returned an error."
            raise ApiClientError(message, status_code=response.status_code)
        if not isinstance(payload, dict):
            raise ApiClientError("The API returned an invalid response.")
        return payload
