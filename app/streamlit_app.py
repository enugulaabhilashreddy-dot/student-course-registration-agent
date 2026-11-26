"""Responsive Streamlit chat UI backed by the existing FastAPI service."""

from __future__ import annotations

from uuid import uuid4

import streamlit as st

from app.ui.api_client import AgentApiClient, ApiClientError


@st.cache_resource
def _api_client() -> AgentApiClient:
    """Share one HTTP connection pool across Streamlit script reruns."""
    return AgentApiClient.from_environment()


def _new_conversation() -> str:
    """Create a unique local thread and initialize its display state."""
    thread_id = str(uuid4())
    conversations = st.session_state.conversations
    conversations[thread_id] = {
        "label": "New conversation",
        "messages": [],
        "status": None,
    }
    st.session_state.active_thread_id = thread_id
    return thread_id


def _initialize_session() -> None:
    """Initialize browser-session conversation history and active thread."""
    st.session_state.setdefault("conversations", {})
    if not st.session_state.conversations:
        _new_conversation()
    elif st.session_state.get("active_thread_id") not in st.session_state.conversations:
        st.session_state.active_thread_id = next(iter(st.session_state.conversations))


def _load_conversation(client: AgentApiClient, thread_id: str) -> None:
    """Refresh one cached conversation from the API without losing cached data on errors."""
    try:
        payload = client.get_conversation(thread_id)
    except ApiClientError as error:
        st.error(str(error))
        return
    if payload is None:
        st.session_state.conversations[thread_id]["messages"] = []
        st.session_state.conversations[thread_id]["status"] = None
        return

    conversation = st.session_state.conversations[thread_id]
    conversation["messages"] = payload.get("messages", [])
    conversation["status"] = payload
    first_user_message = next(
        (
            item.get("content", "")
            for item in conversation["messages"]
            if item.get("role") == "user"
        ),
        "",
    )
    if first_user_message:
        conversation["label"] = _conversation_label(first_user_message)


def _conversation_label(message: str) -> str:
    """Make a concise sidebar label from a conversation's first user message."""
    text = " ".join(message.split())
    return text if len(text) <= 34 else f"{text[:31]}..."


def _render_status(status: dict[str, object] | None) -> None:
    """Show meaningful eligibility and registration state below the transcript."""
    if not status:
        return
    eligibility = status.get("eligibility_result")
    if isinstance(eligibility, dict):
        eligible = eligibility.get("eligible")
        if eligible is True:
            st.success("Registration eligibility: eligible")
        elif eligible is False:
            st.warning("Registration eligibility: not eligible")

    confirmation = status.get("confirmation_status")
    if confirmation == "pending":
        st.info("Registration is waiting for your explicit confirmation.")
    elif confirmation == "declined":
        st.caption("Registration was declined.")

    registration = status.get("registration_status")
    if registration == "registered":
        result = status.get("registration_result")
        registration_id = result.get("registration_id") if isinstance(result, dict) else None
        label = "Registration completed."
        if registration_id:
            label += f" Registration ID: {registration_id}."
        st.success(label)
    elif registration == "failed":
        st.error("Registration could not be completed. Review the assistant message for details.")


def _render_sidebar(client: AgentApiClient) -> None:
    """Render new-chat controls, recent threads, and API health."""
    with st.sidebar:
        st.title("Conversations")
        if st.button("＋ New chat", key="new_chat", use_container_width=True, type="primary"):
            _new_conversation()
            st.rerun()

        for thread_id, conversation in list(st.session_state.conversations.items()):
            label = conversation.get("label") or "New conversation"
            active = thread_id == st.session_state.active_thread_id
            button_label = f"● {label}" if active else label
            if st.button(button_label, key=f"conversation_{thread_id}", use_container_width=True):
                st.session_state.active_thread_id = thread_id
                _load_conversation(client, thread_id)
                st.rerun()

        st.divider()
        try:
            client.health()
            st.caption("Agent API: connected")
        except ApiClientError:
            st.error("Agent API unavailable. Start FastAPI and try again.")


def main() -> None:
    """Render the chat application and send submitted messages to FastAPI."""
    st.set_page_config(
        page_title="Student Course Assistant",
        page_icon="🎓",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        .block-container { max-width: 1050px; padding-top: 2rem; }
        [data-testid="stChatMessage"] { border-radius: 14px; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    _initialize_session()
    client = _api_client()
    _render_sidebar(client)

    st.title("Student Course Assistant")
    st.caption("Ask about courses and eligibility, or start a registration conversation.")

    thread_id = st.session_state.active_thread_id
    conversation = st.session_state.conversations[thread_id]
    messages = conversation["messages"]
    if not messages:
        st.info("Welcome. Ask a course question or tell me which course you want to register for.")

    for message in messages:
        role = message.get("role", "assistant")
        if role not in {"user", "assistant"}:
            continue
        with st.chat_message(role):
            st.markdown(message.get("content", ""))

    _render_status(conversation.get("status"))

    prompt = st.chat_input("Message the course assistant")
    if prompt and prompt.strip():
        clean_prompt = prompt.strip()
        if conversation["label"] == "New conversation":
            conversation["label"] = _conversation_label(clean_prompt)
        messages.append({"role": "user", "content": clean_prompt})
        with st.chat_message("user"):
            st.markdown(clean_prompt)

        try:
            with st.spinner("The assistant is working..."):
                response = client.send_message(thread_id, clean_prompt)
                reply = response.get("reply")
                if not isinstance(reply, str):
                    raise ApiClientError("The API response did not include an assistant reply.")
                messages.append({"role": "assistant", "content": reply})
                conversation["status"] = response
                try:
                    history = client.get_conversation(thread_id)
                    if history is not None:
                        conversation["messages"] = history.get("messages", messages)
                        conversation["status"] = history
                except ApiClientError:
                    # The POST response already contains the reply; retain it if
                    # the transcript refresh alone fails.
                    pass
            st.rerun()
        except ApiClientError as error:
            st.error(str(error))


if __name__ == "__main__":
    main()
