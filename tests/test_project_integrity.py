"""Project-wide provider checks for the Gemini-only runtime."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_runtime_contains_no_openai_integration_or_configuration() -> None:
    runtime_files = [PROJECT_ROOT / "app.py", *sorted((PROJECT_ROOT / "src").rglob("*.py"))]
    forbidden = (
        "chatopenai",
        "langchain_openai",
        "openai_api_key",
        "openai_model",
        "langchain-openai",
        "openaiconfig",
        "load_openai_config",
    )
    matches = [
        f"{path.relative_to(PROJECT_ROOT)}: {term}"
        for path in runtime_files
        for term in forbidden
        if term in path.read_text(encoding="utf-8").lower()
    ]
    assert matches == []
    assert "langchain-openai" not in (
        PROJECT_ROOT / "requirements.txt"
    ).read_text(encoding="utf-8").lower()


def test_report_generator_and_chatbot_share_gemini_configuration() -> None:
    report_source = (PROJECT_ROOT / "src" / "report_generator.py").read_text(
        encoding="utf-8"
    )
    chat_source = (PROJECT_ROOT / "src" / "chat_service.py").read_text(
        encoding="utf-8"
    )

    assert "load_gemini_config" in report_source
    assert "_create_gemini_chat_model" in report_source
    assert "load_gemini_config" in chat_source
    assert "_create_gemini_chat_model" in chat_source
    assert "gemini-3.5-flash-lite" in (
        PROJECT_ROOT / "src" / "gemini_config.py"
    ).read_text(encoding="utf-8")
