"""Gemini-only provider compatibility tests replacing legacy provider tests."""

import sys
from types import ModuleType

import pytest


def test_gemini_chat_response_content_blocks_are_normalized(monkeypatch):
    from src import chat_service

    captured = {}

    class FakeResponse:
        content = [
            {"type": "text", "text": "mRNA is "},
            {"type": "thought_signature", "signature": "ignore-me"},
            {"type": "text", "text": "a temporary instruction copy."},
        ]

    class FakeModel:
        def invoke(self, messages):
            captured["messages"] = messages
            return FakeResponse()

    monkeypatch.setattr(chat_service, "load_gemini_config", lambda: chat_service.GeminiConfig("test-key", "gemini-test"))
    monkeypatch.setattr(chat_service, "_create_gemini_chat_model", lambda config: FakeModel())

    answer = chat_service._invoke_chat(
        "Explain what mRNA is",
        [{"role": "user", "content": "Explain what mRNA is"}],
        None,
    )

    assert answer == "mRNA is\na temporary instruction copy."
    assert captured["messages"]


def test_gemini_empty_content_returns_clear_provider_error(monkeypatch):
    from src import chat_service

    class FakeResponse:
        content = [
            {"type": "thought_signature", "signature": "not-answer-text"},
        ]

    class FakeModel:
        def invoke(self, messages):
            return FakeResponse()

    monkeypatch.setattr(chat_service, "load_gemini_config", lambda: chat_service.GeminiConfig("test-key", "gemini-test"))
    monkeypatch.setattr(chat_service, "_create_gemini_chat_model", lambda config: FakeModel())

    with pytest.raises(chat_service.GeminiServiceError, match="empty chat response"):
        chat_service._invoke_chat("Question", [], None)


def test_gemini_provider_errors_remain_distinct(monkeypatch):
    from src import chat_service

    class FakeModel:
        def invoke(self, messages):
            raise TimeoutError("network timeout")

    monkeypatch.setattr(chat_service, "load_gemini_config", lambda: chat_service.GeminiConfig("test-key", "gemini-test"))
    monkeypatch.setattr(chat_service, "_create_gemini_chat_model", lambda config: FakeModel())

    with pytest.raises(chat_service.GeminiServiceError, match="network request"):
        chat_service._invoke_chat("Question", [], None)


def test_colab_secret_helper_is_inactive_without_ipython_kernel(monkeypatch):
    from src import gemini_config

    ipython = ModuleType("IPython")
    ipython.get_ipython = lambda: None
    monkeypatch.setitem(sys.modules, "IPython", ipython)

    assert gemini_config.load_colab_gemini_key() == ""


def test_colab_secret_helper_reads_active_notebook(monkeypatch):
    from src import gemini_config

    ipython = ModuleType("IPython")
    ipython.get_ipython = lambda: object()
    google_module = ModuleType("google")
    google_module.__path__ = []
    colab_module = ModuleType("google.colab")
    colab_module.userdata = type(
        "UserData",
        (),
        {"get": staticmethod(lambda name: "active-colab-secret")},
    )
    google_module.colab = colab_module
    monkeypatch.setitem(sys.modules, "IPython", ipython)
    monkeypatch.setitem(sys.modules, "google", google_module)
    monkeypatch.setitem(sys.modules, "google.colab", colab_module)

    assert gemini_config.load_colab_gemini_key() == "active-colab-secret"


def test_gemini_model_cache_invalidates_by_key_and_model(monkeypatch):
    from src import gemini_config

    gemini_config.clear_gemini_model_cache()
    created = []

    provider = ModuleType("langchain_google_genai")

    class FakeModel:
        def __init__(self, **kwargs):
            created.append(kwargs)

    provider.ChatGoogleGenerativeAI = FakeModel
    monkeypatch.setitem(sys.modules, "langchain_google_genai", provider)

    first = gemini_config.create_gemini_chat_model(
        gemini_config.GeminiConfig("key-a", "gemini-a")
    )
    second = gemini_config.create_gemini_chat_model(
        gemini_config.GeminiConfig("key-a", "gemini-a")
    )
    third = gemini_config.create_gemini_chat_model(
        gemini_config.GeminiConfig("key-b", "gemini-a")
    )
    assert first is second
    assert first is not third
    assert len(created) == 2
    assert created[0]["timeout"] == 30
    assert created[0]["max_retries"] == 1
