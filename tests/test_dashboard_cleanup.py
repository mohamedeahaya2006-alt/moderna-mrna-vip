"""Focused tests for the professional five-page Streamlit dashboard."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_week1_and_week3_summaries_removed_from_app_source():
    source = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")

    forbidden = (
        "Week 1 model results",
        "Week 3 retrieval",
        "Mean measured retrieval latency",
        "Selected model:",
        "indexed chunks",
    )
    assert all(term not in source for term in forbidden)
    assert '"Overview"' in source
    assert '"Performance"' in source
    assert '"Sequence Analyzer"' in source
    assert '"RAG Knowledge"' in source
    assert '"AI Chatbot"' in source
    assert '"Reports"' in source


def test_overview_has_no_model_or_retrieval_development_summaries():
    app_source = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
    assert "outputs/model_comparison.json" not in app_source
    assert "rag_retrieval_results.json" not in app_source
    assert "render_overview" in app_source
    assert "educational engineering demonstration" in app_source


def test_five_navigation_destinations_are_declared():
    source = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
    assert source.count('"Overview"') >= 1
    assert source.count('"Performance"') >= 1
    assert source.count('"Sequence Analyzer"') >= 1
    assert source.count('"RAG Knowledge"') >= 1
    assert source.count('"AI Chatbot"') >= 1
    assert source.count('"Reports"') >= 1


def test_performance_preserves_three_panel_dashboard(monkeypatch, tmp_path):
    from src import dashboard

    monkeypatch.setattr(
        dashboard,
        "_load_roc_data",
        lambda *args: ([0, 0, 1, 1], [0.1, 0.4, 0.6, 0.9]),
    )
    monkeypatch.setattr(
        dashboard,
        "self_attention",
        lambda embeddings: (
            __import__("numpy").full((15, 15), 1 / 15),
            __import__("numpy").zeros((15, 8)),
        ),
    )
    destination = tmp_path / "dashboard.png"
    result = dashboard.build_dashboard(
        rag_latency_seconds=0.1,
        llm_latency_seconds=1.2,
        output_path=destination,
    )
    assert result.is_file()
    from PIL import Image

    with Image.open(result) as image:
        assert image.size == (3260, 1100)
        assert image.info["dpi"][0] >= 180


def test_missing_optional_dashboard_image_is_safe():
    source = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
    assert "performance visualization is not currently available" in source
    assert "Week 1 and Week 3 outputs" not in source


def test_app_does_not_initialize_gemini_or_chromadb_on_overview():
    source = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
    preamble = source.split("st.set_page_config", 1)[0]
    assert "src.gemini_config" not in preamble
    assert "src.report_generator" not in preamble
    assert "src.chat_service" not in preamble
    assert "src.rag_index" not in preamble
    assert "render_overview()" in source


def test_streamlit_overview_renders_with_five_navigation_options():
    try:
        from streamlit.testing.v1 import AppTest
    except ImportError:
        return

    app_test = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
    app_test.run()
    assert not app_test.exception
    nav = app_test.sidebar.radio
    assert nav
    labels = list(nav[0].options)
    assert labels == [
        "Overview",
        "Performance",
        "Sequence Analyzer",
        "RAG Knowledge",
        "AI Chatbot",
        "Reports",
    ]


def test_reports_page_has_generate_button_and_no_generation_on_open(monkeypatch):
    try:
        from streamlit.testing.v1 import AppTest
    except ImportError:
        return

    app_test = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=10)
    app_test.run()
    nav = app_test.sidebar.radio
    nav[0].set_value("Reports")
    app_test.run()
    assert not app_test.exception
    buttons = [button.label for button in app_test.button]
    assert "Generate Sample Report" in buttons
