"""Streamlit chat screen backed by isolated, continuous conversation state."""

from __future__ import annotations

import uuid

import streamlit as st

from src.chat_service import (
    GeminiServiceError,
    MissingGeminiAPIKeyError,
    clear_conversation,
    get_active_messages,
    initialize_chat_state,
    start_new_chat,
    submit_user_message,
)


def render_chatbot() -> None:
    initialize_chat_state(st.session_state)
    st.title("💬 Moderna mRNA-VIP AI Chatbot")
    st.caption(
        "General educational chat and source-grounded questions about the supplied "
        "course reference. Not medical advice."
    )

    controls = st.columns(2)
    if controls[0].button("＋ New Chat", use_container_width=True):
        start_new_chat(st.session_state)
        st.rerun()
    if controls[1].button("Clear Conversation", use_container_width=True):
        clear_conversation(st.session_state)
        st.rerun()

    messages = get_active_messages(st.session_state)
    for item in messages:
        with st.chat_message(item["role"]):
            st.markdown(item["content"])

    prompt = st.chat_input("Message the mRNA-VIP assistant")
    if prompt:
        request_id = str(uuid.uuid4())
        try:
            with st.spinner("Generating response..."):
                answer, sources = submit_user_message(
                    st.session_state,
                    prompt,
                    request_id=request_id,
                )
            st.rerun()
        except MissingGeminiAPIKeyError as error:
            st.error(str(error))
            st.info("Conversation remains saved. Configure the key and submit a new message.")
        except GeminiServiceError as error:
            st.error(str(error))
            st.info("Your message is retained; no conversation history was cleared.")
        except Exception as error:
            st.error(f"Could not process this message ({type(error).__name__}).")

    active_messages = get_active_messages(st.session_state)
    if active_messages and active_messages[-1]["role"] == "assistant":
        sources = st.session_state.get("last_chat_sources", [])
        if sources:
            with st.expander("Retrieved source references"):
                for source in sources:
                    metadata = source.get("metadata", {})
                    st.caption(
                        f"{metadata.get('source_filename', 'Guidelines')} — "
                        f"{metadata.get('section_name', 'Reference section')}, "
                        f"chunk {metadata.get('chunk_index', '?')}"
                    )
                    st.write(source.get("text", ""))
    metrics = st.session_state.get("chat_performance_metrics")
    if metrics:
        with st.expander("Response performance"):
            for name, value in sorted(metrics.items()):
                st.caption(f"{name.replace('_', ' ')}: {float(value):.4f} s")
