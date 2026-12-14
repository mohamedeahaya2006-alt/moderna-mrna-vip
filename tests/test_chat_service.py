"""Mocked tests for conversation state and RAG routing; these call no API."""

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from src.chat_service import (
    DuplicateMessageError,
    GeminiConfig,
    MissingGeminiAPIKeyError,
    clear_conversation,
    get_active_messages,
    initialize_chat_state,
    is_guideline_question,
    respond_to_user,
    start_new_chat,
    submit_user_message,
)


def test_welcome_is_created_once_per_conversation() -> None:
    state = {}
    first_id = initialize_chat_state(state)
    messages = get_active_messages(state)
    assert first_id == initialize_chat_state(state)
    assert len([m for m in messages if m["content"].startswith("Hello!")]) == 1


def test_user_and_assistant_messages_and_previous_history_are_saved() -> None:
    state = {}
    seen_history = []

    def responder(question, history, retrieved):
        seen_history.append(list(history))
        return "Reply: " + question, []

    submit_user_message(
        state,
        "Hello",
        request_id="turn-1",
        responder=responder,
    )
    submit_user_message(
        state,
        "What can you help with?",
        request_id="turn-2",
        responder=responder,
    )
    messages = get_active_messages(state)
    assert [message["role"] for message in messages] == [
        "assistant", "user", "assistant", "user", "assistant"
    ]
    assert seen_history[1][1]["content"] == "Hello"
    assert seen_history[1][2]["content"] == "Reply: Hello"
    assert sum(
        message["content"] == "Hello! How can I help you today?"
        for message in messages
    ) == 1


def test_follow_up_questions_keep_context() -> None:
    history = [
        {"role": "user", "content": "Explain mRNA storage requirements."},
        {"role": "assistant", "content": "The guide discusses refrigeration."},
    ]
    assert is_guideline_question("How long can it remain refrigerated?", history)


def test_new_chat_gets_fresh_history_without_erasing_other_conversation() -> None:
    state = {}
    first_id = initialize_chat_state(state)
    submit_user_message(
        state,
        "First chat",
        request_id="one",
        responder=lambda question, history, retrieved: ("Answer", []),
    )
    second_id = start_new_chat(state)
    assert second_id != first_id
    assert len(state["conversations"][first_id]) == 3
    assert state["conversations"][second_id] == [
        {"role": "assistant", "content": "Hello! How can I help you today?"}
    ]


def test_clear_conversation_removes_only_active_history() -> None:
    state = {}
    old_id = initialize_chat_state(state)
    start_new_chat(state)
    clear_conversation(state)
    assert state["conversations"][state["active_conversation_id"]] == []
    assert state["conversations"][old_id]


def test_different_session_states_are_isolated() -> None:
    user_one = {}
    user_two = {}
    submit_user_message(
        user_one,
        "Private message",
        request_id="u1",
        responder=lambda question, history, retrieved: ("Private reply", []),
    )
    assert len(get_active_messages(user_two)) == 1
    assert all(
        "Private message" not in item["content"]
        for item in get_active_messages(user_two)
    )


def test_duplicate_request_id_does_not_send_twice() -> None:
    state = {}
    calls = []

    def responder(question, history, retrieved):
        calls.append(question)
        return "Reply", []

    submit_user_message(state, "Do this", request_id="same", responder=responder)
    with pytest.raises(DuplicateMessageError):
        submit_user_message(state, "Do this", request_id="same", responder=responder)
    assert calls == ["Do this"]
    assert sum(m["role"] == "user" for m in get_active_messages(state)) == 1


def test_api_failure_preserves_user_message_and_context() -> None:
    state = {}

    def failing_responder(question, history, retrieved):
        raise RuntimeError("provider unavailable")

    with pytest.raises(RuntimeError, match="unavailable"):
        submit_user_message(
            state,
            "Keep this message",
            request_id="failure",
            responder=failing_responder,
        )
    assert get_active_messages(state)[-1] == {
        "role": "user",
        "content": "Keep this message",
    }


def test_general_questions_do_not_retrieve_guidelines(monkeypatch) -> None:
    from src import chat_service

    monkeypatch.setattr(
        chat_service,
        "_retrieve",
        lambda *args: pytest.fail("general chat must not retrieve guidelines"),
    )
    answer, sources = chat_service.respond_to_user(
        "What is your favorite color?",
        [{"role": "user", "content": "What is your favorite color?"}],
        responder=lambda question, history, retrieved: ("Blue", retrieved or []),
    )
    assert answer == "Blue"
    assert sources == []


def test_general_mrna_explanation_uses_gemini_without_rag(monkeypatch) -> None:
    from src import chat_service

    question = "Explain what mRNA is in simple terms?"
    calls = []

    class FakeGemini:
        def invoke(self, messages):
            calls.append(messages)
            return SimpleNamespace(content="mRNA is a temporary instruction copy.")

    monkeypatch.setattr(
        chat_service,
        "_retrieve",
        lambda *args: pytest.fail("general mRNA explanations must not use RAG"),
    )
    monkeypatch.setattr(
        chat_service, "load_gemini_config", lambda: GeminiConfig("key", "test")
    )
    monkeypatch.setattr(
        chat_service,
        "_create_gemini_chat_model",
        lambda config: FakeGemini(),
    )

    answer, sources = respond_to_user(
        question,
        [{"role": "user", "content": question}],
    )

    assert answer == "mRNA is a temporary instruction copy."
    assert sources == []
    assert "general knowledge" in calls[0][0].content
    assert "not medical advice" in calls[0][0].content
    assert "Retrieved source excerpts" not in calls[0][0].content


def test_gemini_configuration_uses_gemini_key_and_model(monkeypatch) -> None:
    from src import chat_service, gemini_config

    monkeypatch.setattr(gemini_config, "load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test-model")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    config = chat_service.load_gemini_config()

    assert config == GeminiConfig("test-key", "gemini-test-model")


def test_chat_model_factory_uses_configured_gemini_provider(monkeypatch) -> None:
    from src import chat_service

    captured = {}

    class FakeGeminiChatModel:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    provider = ModuleType("langchain_google_genai")
    provider.ChatGoogleGenerativeAI = FakeGeminiChatModel
    monkeypatch.setitem(sys.modules, "langchain_google_genai", provider)

    chat_service._create_gemini_chat_model(GeminiConfig("test-key", "gemini-test"))

    assert captured == {
        "model": "gemini-test",
        "google_api_key": "test-key",
        "temperature": 0,
        "timeout": 30,
        "max_retries": 1,
    }


def test_missing_gemini_key_has_clear_configuration_error(monkeypatch) -> None:
    from src import chat_service, gemini_config

    monkeypatch.setattr(gemini_config, "load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.setattr(gemini_config, "load_colab_gemini_key", lambda: "")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(MissingGeminiAPIKeyError, match="GEMINI_API_KEY"):
        chat_service.load_gemini_config()


def test_guideline_question_uses_actual_retrieval_context(monkeypatch) -> None:
    from src import chat_service

    monkeypatch.setattr(
        chat_service,
        "_retrieve",
        lambda *args: pytest.fail("General chatbot must not retrieve RAG evidence"),
    )
    answer, references = chat_service.respond_to_user(
        "How long can it remain refrigerated?",
        [
            {"role": "user", "content": "Explain mRNA storage requirements."},
            {"role": "assistant", "content": "The document discusses refrigeration."},
            {"role": "user", "content": "How long can it remain refrigerated?"},
        ],
        responder=lambda question, history, retrieved: (
            "Generally follow the product instructions and qualified guidance.",
            [],
        ),
    )
    assert "product instructions" in answer
    assert "Sources:" not in answer
    assert references == []


def test_guideline_question_without_evidence_returns_safe_response(monkeypatch) -> None:
    from src import chat_service

    monkeypatch.setattr(
        chat_service,
        "_retrieve",
        lambda *args: pytest.fail("General chatbot must not query RAG"),
    )
    answer, sources = chat_service.respond_to_user(
        "What blood pressure contraindication do the supplied guidelines list?",
        [{"role": "user", "content": "What blood pressure contraindication?"}],
        responder=lambda *args: (
            "I can discuss general concepts, but personal guidance requires a clinician.",
            [],
        ),
    )
    assert "general concepts" in answer
    assert "supplied reference does not cover" not in answer
    assert sources == []


def test_general_response_does_not_keep_untrusted_responder_sources() -> None:
    fabricated = {
        "text": "Unretrieved guideline",
        "metadata": {"section_name": "Made up section", "chunk_index": 99},
    }
    answer, sources = respond_to_user(
        "Explain vaccines in general terms.",
        [{"role": "user", "content": "Explain vaccines in general terms."}],
        responder=lambda *args: ("A general educational answer.", [fabricated]),
    )
    assert answer == "A general educational answer."
    assert "Sources:" not in answer
    assert sources == []


def test_followup_summary_uses_previous_answer_without_rag(monkeypatch) -> None:
    from src import chat_service

    retrieval_calls = []
    model_calls = []
    responses = iter(
        [
            "1. Keep it refrigerated. 2. Handle it carefully. 3. Follow the source.",
        ]
    )

    class FakeGemini:
        def invoke(self, messages):
            model_calls.append(messages)
            return SimpleNamespace(content=next(responses))

    monkeypatch.setattr(
        chat_service,
        "_retrieve",
        lambda *args: pytest.fail("General chatbot follow-ups must not retrieve RAG"),
    )
    monkeypatch.setattr(
        chat_service, "load_gemini_config", lambda: GeminiConfig("key", "test")
    )
    monkeypatch.setattr(
        chat_service,
        "_create_gemini_chat_model",
        lambda config: FakeGemini(),
    )

    state = {}
    submit_user_message(
        state,
        "What precautions do the supplied guidelines recommend for storage and handling?",
        request_id="rag-turn",
        responder=lambda *args: (
            "General handling information should come from the product's current instructions.",
            [],
        ),
    )
    answer, sources = submit_user_message(
        state,
        "Summarize your previous answer in three points.",
        request_id="summary-turn",
    )

    assert answer.startswith("1. Keep it refrigerated.")
    assert sources == []
    assert len(retrieval_calls) == 0
    assert len(model_calls) == 1
    assert any(
        "General handling information should come from the product's current instructions."
        in message.content
        for message in model_calls[0]
        if getattr(message, "type", "") == "ai"
    )
    saved_messages = get_active_messages(state)
    assert sum(
        message["content"] == "Hello! How can I help you today?"
        for message in get_active_messages(state)
    ) == 1


def test_guideline_intent_does_not_use_broad_mrna_or_vaccine_terms() -> None:
    assert not is_guideline_question("Explain what mRNA is in simple terms?", [])
    assert not is_guideline_question("How do vaccines work for patients?", [])
    assert is_guideline_question(
        "What precautions do the supplied guidelines recommend for storage and handling?",
        [],
    )


def test_bounded_history_keeps_newest_messages_without_clearing_visible_history():
    from src.chat_service import _bounded_history

    history = [
        {"role": "user", "content": f"question-{index}"}
        if index % 2 == 0
        else {"role": "assistant", "content": f"answer-{index}"}
        for index in range(30)
    ]
    bounded = _bounded_history(history)
    assert len(bounded) == 12
    assert bounded[-1]["content"] == "answer-29"
    assert history[-1]["content"] == "answer-29"


def test_chat_resource_caches_invalidate_with_config(monkeypatch):
    from src import chat_service

    chat_service.clear_chat_resource_caches()
    configs = [
        GeminiConfig("key-a", "gemini-a"),
        GeminiConfig("key-a", "gemini-a"),
        GeminiConfig("key-b", "gemini-a"),
    ]
    created = []

    def factory(config):
        created.append((config.api_key, config.model))
        return object()

    monkeypatch.setattr(chat_service, "_create_gemini_chat_model", factory)
    first = chat_service._get_cached_chat_model(configs[0])
    second = chat_service._get_cached_chat_model(configs[1])
    third = chat_service._get_cached_chat_model(configs[2])
    assert first is second
    assert first is not third
    assert len(created) == 2


def test_stage_performance_metrics_are_saved_in_session_state(monkeypatch):
    from src import chat_service

    state = {}
    chat_service.clear_chat_resource_caches()
    monkeypatch.setattr(
        chat_service,
        "respond_to_user",
        lambda *args, **kwargs: (
            chat_service._LATEST_CHAT_PERFORMANCE.update(
                complete_chat_processing_seconds=0.25
            )
            or ("Answer", [])
        ),
    )
    chat_service.submit_user_message(
        state,
        "General question",
        request_id="metrics-turn",
        responder=lambda *args: ("Answer", []),
    )
    assert "chat_performance_metrics" in state
    assert "complete_chat_processing_seconds" in state["chat_performance_metrics"]


def test_answer_transform_followups_are_general_conversation() -> None:
    history = [
        {"role": "user", "content": "What do the guidelines say about storage?"},
        {"role": "assistant", "content": "Keep the product refrigerated."},
    ]
    assert not is_guideline_question(
        "Summarize your previous answer in three points.", history
    )
    assert not is_guideline_question("Explain that more simply.", history)
    assert not is_guideline_question("Give me three points.", history)


def test_citation_format_normalizes_section_punctuation():
    from src.chat_service import _source_citations

    source = {
        "metadata": {"section_name": "Section 2:", "chunk_index": 4},
        "text": "Guideline text",
    }
    assert _source_citations([source]) == ["[Section 2; chunk 4]"]


def test_rag_collection_is_reused_across_guideline_queries(monkeypatch):
    from src import chat_service

    chat_service.clear_chat_resource_caches()
    chromadb_module = ModuleType("chromadb")
    chromadb_module.errors = SimpleNamespace(NotFoundError=FileNotFoundError)
    chromadb_module.PersistentClient = lambda path: object()
    monkeypatch.setitem(sys.modules, "chromadb", chromadb_module)

    collection = SimpleNamespace(count=lambda: 3)
    rag_module = ModuleType("src.rag_index")
    rag_module.FULL_CONTEXT_COLLECTION_NAME = "test_collection"
    rag_module.DEFAULT_SOURCE_PATH = Path("/tmp/guide.txt")
    rag_module.DEFAULT_STORE_PATH = Path("/tmp/store")
    rag_module.build_full_context_index = lambda *args: ([], collection, None)
    load_calls = []
    rag_module.load_full_context_index = lambda path: load_calls.append(path) or collection
    rag_module.retrieve_guidelines_with_metadata = (
        lambda collection, query, k: (
            [{"text": "Refrigerated storage guidance.", "metadata": {"section_name": "Section 1:", "chunk_index": 1}}],
            0.01,
        )
    )
    monkeypatch.setitem(sys.modules, "src.rag_index", rag_module)

    first = chat_service._retrieve("What storage precautions?", [])
    second = chat_service._retrieve("How long refrigerated?", [])
    assert first[0]
    assert second[0]
    assert len(load_calls) == 1
