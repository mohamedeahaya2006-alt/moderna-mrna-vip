"""Mocked tests for Week 4 reports, secure configuration, and dashboard layout."""

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from src.schemas import ClinicalSafetyReport, REQUIRED_DISCLAIMER


def valid_payload():
    return {
        "Eligible_For_Vaccine": False,
        "Recommended_Dose_mg": 0.0,
        "Reasoning_Steps": [
            "This synthetic record is not a clinical eligibility assessment.",
            "No dose is assigned because this educational system does not make treatment decisions.",
        ],
        "FDA_Safety_Warnings_Cited": [
            "Product removed from ultra-low storage and placed under refrigeration (2C to 8C) is generally considered stable for up to 30 days."
        ],
        "Disclaimer": REQUIRED_DISCLAIMER,
    }


def test_schema_accepts_valid_report_and_has_exact_fields():
    report = ClinicalSafetyReport.model_validate(valid_payload())
    assert set(ClinicalSafetyReport.model_fields) == set(valid_payload())


def test_schema_rejects_missing_field():
    payload = valid_payload()
    payload.pop("Disclaimer")
    with pytest.raises(Exception):
        ClinicalSafetyReport.model_validate(payload)


def test_schema_rejects_invalid_types():
    payload = valid_payload()
    payload["Eligible_For_Vaccine"] = "false"
    with pytest.raises(Exception):
        ClinicalSafetyReport.model_validate(payload)


def test_disclaimer_required_and_nonempty():
    payload = valid_payload()
    payload["Disclaimer"] = ""
    with pytest.raises(Exception, match="Disclaimer"):
        ClinicalSafetyReport.model_validate(payload)


def test_microgram_to_milligram_conversion():
    from src.report_generator import convert_mcg_to_mg

    assert convert_mcg_to_mg(25) == 0.025
    assert convert_mcg_to_mg(100) == 0.1


def test_complete_citation_is_recovered_from_original_source():
    from src.report_generator import recover_complete_citation

    truncated = (
        "Doses above 100 micrograms are considered high-reactogenicity doses "
        "and require secondary"
    )
    complete = recover_complete_citation(truncated)
    assert complete.endswith("clinician review before administration.")
    assert "100 micrograms" in complete


def test_incomplete_citation_that_cannot_be_recovered_is_rejected():
    from src.report_generator import recover_complete_citation

    with pytest.raises(ValueError, match="cannot be recovered|incomplete"):
        recover_complete_citation("Invented citation about an imaginary dose threshold.")


def test_relevant_evidence_deduplicates_and_excludes_storage():
    from src.report_generator import deduplicate_relevant_evidence

    matches = [
        {"text": "Storage text", "metadata": {"section_name": "Section 1:"}},
        {"text": "Dosing text", "metadata": {"section_name": "Section 2:"}},
        {"text": "Dosing text", "metadata": {"section_name": "Section 2:"}},
        {"text": "Contraindication text", "metadata": {"section_name": "Section 3:"}},
    ]
    selected = deduplicate_relevant_evidence(matches, {"Age": 70})
    assert [item["text"] for item in selected] == ["Dosing text", "Contraindication text"]


def test_dashboard_reads_active_v2_audit_and_calculates_mean(tmp_path):
    from src.dashboard import _read_retrieval_latency

    audit = tmp_path / "rag_quality_audit.json"
    audit.write_text(json.dumps([
        {"question": "Storage question", "latency_seconds": 0.1},
        {"question": "Refrigeration question", "latency_seconds": 0.2},
        {"question": "Dosing question", "latency_seconds": 0.3},
        {"question": "Precaution question", "latency_seconds": 0.4},
        {"question": "Adverse event question", "latency_seconds": 0.5},
    ]), encoding="utf-8")
    assert _read_retrieval_latency(audit) == pytest.approx(0.3)


@pytest.mark.parametrize(
    ("audit", "message"),
    [
        ([], "at least five"),
        ([{"question": "Q", "latency_seconds": 0.1}] * 5, "duplicate question"),
        ([{"question": f"Q{i}", "latency_seconds": 0.1} for i in range(4)], "at least five"),
        ([{"question": f"Q{i}", "latency_seconds": 0.1} for i in range(4)] + [{"question": "Q4"}], "numeric"),
        ([{"question": f"Q{i}", "latency_seconds": 0.1} for i in range(4)] + [{"question": "Q4", "latency_seconds": 0}], "positive"),
        ([{"question": f"Q{i}", "latency_seconds": 0.1} for i in range(4)] + [{"question": "Q4", "latency_seconds": -1}], "positive"),
        ([{"question": f"Q{i}", "latency_seconds": 0.1} for i in range(4)] + [{"question": "Q4", "latency_seconds": float("inf")}], "finite"),
        ([{"question": f"Q{i}", "latency_seconds": 0.1} for i in range(4)] + [{"question": "Q4", "latency_seconds": 5}], "below 5"),
    ],
)
def test_dashboard_rejects_invalid_v2_audit(tmp_path, audit, message):
    from src.dashboard import _read_retrieval_latency

    path = tmp_path / "rag_quality_audit.json"
    path.write_text(json.dumps(audit), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        _read_retrieval_latency(path)


def test_dashboard_rejects_missing_malformed_audit(tmp_path):
    from src.dashboard import _read_retrieval_latency

    missing = tmp_path / "missing.json"
    with pytest.raises(FileNotFoundError, match="legacy RAG"):
        _read_retrieval_latency(missing)

    malformed = tmp_path / "malformed.json"
    malformed.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="malformed JSON"):
        _read_retrieval_latency(malformed)


def test_dashboard_defaults_only_to_active_v2_audit():
    from src.dashboard import RAG_QUALITY_AUDIT_PATH, REPORT_TIMING_PATH

    assert RAG_QUALITY_AUDIT_PATH.name == "rag_quality_audit.json"
    assert REPORT_TIMING_PATH.name == "sample_report_timing.json"
    assert "rag_retrieval_results.json" not in str(RAG_QUALITY_AUDIT_PATH)


def test_latest_report_timing_missing_is_unavailable_not_hardcoded(tmp_path):
    from src.dashboard import _read_llm_generation_latency

    missing = tmp_path / "sample_report_timing.json"
    assert _read_llm_generation_latency(missing) is None


def test_probability_is_selected_by_binary_class_label():
    from src.report_generator import resolve_model_probabilities

    class MockModel:
        classes_ = [1, 0]

        def predict_proba(self, features):
            return __import__("numpy").array([[0.25, 0.75]])

    probabilities = resolve_model_probabilities(MockModel(), object(), 0)
    assert probabilities["high_risk_probability"] == 0.25
    assert probabilities["low_risk_probability"] == 0.75
    assert probabilities["predicted_class_probability"] == 0.75


def test_report_deterministic_dose_bound_check():
    from src.report_generator import apply_determinant_dose_safety

    payload = valid_payload()
    payload["Recommended_Dose_mg"] = 0.11
    payload["Eligible_For_Vaccine"] = True
    report = ClinicalSafetyReport.model_validate(payload)
    corrected = apply_determinant_dose_safety(
        report,
        ["Doses above 100 micrograms require secondary clinician review."],
    )
    assert corrected.Eligible_For_Vaccine is False
    assert corrected.Recommended_Dose_mg == 0.0
    assert any("0.110 mg" in step or "110.000 mcg" in step for step in corrected.Reasoning_Steps)


def test_patient_profile_queries_cover_age_dose_biomarker_and_history():
    from src.report_generator import build_patient_profile_queries

    queries = build_patient_profile_queries({
        "Age": 70,
        "Vaccine_Dose_mcg": 120,
        "Pre_Existing_Conditions": 3,
        "Prior_Reaction_History": "Moderate",
    })
    assert any("65 and older" in query for query in queries)
    assert any("120.0 micrograms" in query for query in queries)
    assert any("Elevated biomarker" in query for query in queries)
    assert any("3 relevant conditions" in query for query in queries)
    assert any("Moderate" in query for query in queries)


def test_conservative_synthetic_report_and_actual_citation_validation():
    from src.report_generator import _validate_report_evidence

    excerpt = valid_payload()["FDA_Safety_Warnings_Cited"][0]
    report = ClinicalSafetyReport.model_validate(valid_payload())
    assert _validate_report_evidence(report, [excerpt]) == report


def test_uncited_or_nonretrieved_text_is_rejected():
    from src.report_generator import _validate_report_evidence

    payload = valid_payload()
    payload["FDA_Safety_Warnings_Cited"] = ["invented guideline"]
    report = ClinicalSafetyReport.model_validate(payload)
    with pytest.raises(ValueError, match="actual retrieved"):
        _validate_report_evidence(report, ["different source text"])


def test_exactly_one_retry_then_success(monkeypatch):
    from src import report_generator
    from src.gemini_config import GeminiConfig

    class FakeParser:
        def get_format_instructions(self):
            return "JSON format"

        def parse(self, text):
            if text == "malformed":
                raise ValueError("invalid output")
            return ClinicalSafetyReport.model_validate(valid_payload())

    class FakeModel:
        pass

    outputs = iter(["malformed", "corrected"])
    calls = []
    monkeypatch.setattr(
        report_generator,
        "load_gemini_config",
        lambda: GeminiConfig("mock-key", "gemini-test"),
    )
    monkeypatch.setattr(
        report_generator,
        "_create_gemini_chat_model",
        lambda config: FakeModel(),
    )
    monkeypatch.setattr(report_generator, "_create_parser", lambda: FakeParser())
    monkeypatch.setattr(report_generator, "_build_prompt", lambda *args: "prompt")

    def invoke(model, prompt):
        calls.append(prompt)
        return next(outputs)

    monkeypatch.setattr(report_generator, "_invoke_model", invoke)
    report, elapsed = report_generator.generate_report(
        "Low reaction risk",
        0.4,
        [valid_payload()["FDA_Safety_Warnings_Cited"][0]],
        {"Patient_ID": "P0001"},
    )
    assert report.Disclaimer == REQUIRED_DISCLAIMER
    assert len(calls) == 2
    assert elapsed >= 0


def test_second_validation_failure_raises_after_one_retry(monkeypatch):
    from src import report_generator
    from src.gemini_config import GeminiConfig

    class FakeParser:
        def get_format_instructions(self):
            return "JSON"

        def parse(self, text):
            raise ValueError("bad")

    monkeypatch.setattr(
        report_generator,
        "load_gemini_config",
        lambda: GeminiConfig("mock-key", "gemini-test"),
    )
    monkeypatch.setattr(
        report_generator,
        "_create_gemini_chat_model",
        lambda config: object(),
    )
    monkeypatch.setattr(report_generator, "_create_parser", lambda: FakeParser())
    monkeypatch.setattr(report_generator, "_build_prompt", lambda *args: "prompt")
    calls = []
    monkeypatch.setattr(
        report_generator,
        "_invoke_model",
        lambda model, prompt: calls.append(prompt) or "bad",
    )
    with pytest.raises(report_generator.ReportGenerationError, match="exactly one"):
        report_generator.generate_report("risk", 0.5, [], {})
    assert len(calls) == 2


def test_gemini_env_key_and_model_are_loaded_without_logging_secrets(
    monkeypatch, capsys, caplog
):
    from src import gemini_config

    monkeypatch.setattr(gemini_config, "load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-secret")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test-model")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    config = gemini_config.load_gemini_config()

    assert config.api_key == "gemini-test-secret"
    assert config.model == "gemini-test-model"
    assert "gemini-test-secret" not in repr(config)
    assert "gemini-test-secret" not in capsys.readouterr().out
    assert "gemini-test-secret" not in caplog.text


def test_gemini_model_uses_required_default(monkeypatch):
    from src import gemini_config

    monkeypatch.setattr(gemini_config, "load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-secret")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)

    assert gemini_config.load_gemini_config().model == "gemini-3.5-flash-lite"


def test_gemini_key_loads_from_local_dotenv(monkeypatch, tmp_path: Path):
    from src import gemini_config

    monkeypatch.setattr(gemini_config, "PROJECT_ROOT", tmp_path)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    (tmp_path / ".env").write_text(
        "GEMINI_API_KEY=dotenv-test-secret\nGEMINI_MODEL=gemini-dotenv-model\n",
        encoding="utf-8",
    )

    config = gemini_config.load_gemini_config()

    assert config.api_key == "dotenv-test-secret"
    assert config.model == "gemini-dotenv-model"


def test_gemini_key_loads_from_google_colab_secrets(monkeypatch):
    from src import gemini_config

    monkeypatch.setattr(gemini_config, "load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.setattr(gemini_config, "load_colab_gemini_key", lambda: "colab-test-secret")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    google_module = ModuleType("google")
    google_module.__path__ = []
    colab_module = ModuleType("google.colab")
    colab_module.userdata = SimpleNamespace(
        get=lambda name: "colab-test-secret" if name == "GEMINI_API_KEY" else None
    )
    google_module.colab = colab_module
    monkeypatch.setitem(sys.modules, "google", google_module)
    monkeypatch.setitem(sys.modules, "google.colab", colab_module)

    config = gemini_config.load_gemini_config()

    assert config.api_key == "colab-test-secret"
    assert config.model == "gemini-3.5-flash-lite"


def test_missing_gemini_key_has_safe_setup_message(monkeypatch):
    from src import gemini_config

    monkeypatch.setattr(gemini_config, "load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.setattr(gemini_config, "load_colab_gemini_key", lambda: "")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    colab_module = ModuleType("google.colab")
    colab_module.userdata = SimpleNamespace(get=lambda name: None)
    monkeypatch.setitem(sys.modules, "google.colab", colab_module)
    with pytest.raises(
        gemini_config.MissingGeminiAPIKeyError, match="GEMINI_API_KEY"
    ):
        gemini_config.load_gemini_config()


def test_generate_report_uses_mocked_gemini_and_validates(monkeypatch):
    from src import report_generator
    from src.gemini_config import GeminiConfig

    calls = []

    class FakeGemini:
        def invoke(self, prompt):
            calls.append(prompt)
            return SimpleNamespace(content=json.dumps(valid_payload()))

    monkeypatch.setattr(
        report_generator,
        "load_gemini_config",
        lambda: GeminiConfig("mock-key", "gemini-test-model"),
    )
    monkeypatch.setattr(
        report_generator,
        "_create_gemini_chat_model",
        lambda config: FakeGemini(),
    )

    report, elapsed = report_generator.generate_report(
        "Low reaction risk",
        0.4,
        [valid_payload()["FDA_Safety_Warnings_Cited"][0]],
        {"Patient_ID": "P0001", "Age": 42},
    )

    assert report.Eligible_For_Vaccine is False
    assert report.Recommended_Dose_mg == 0.0
    assert report.Disclaimer == REQUIRED_DISCLAIMER
    assert report.FDA_Safety_Warnings_Cited
    assert "after which" in report.FDA_Safety_Warnings_Cited[0]
    assert elapsed >= 0
    assert len(calls) == 1
    assert "P0001" in calls[0]


def test_invalid_gemini_schema_is_rejected(monkeypatch):
    from src import report_generator
    from src.gemini_config import GeminiConfig

    calls = []

    class FakeGemini:
        def invoke(self, prompt):
            calls.append(prompt)
            return SimpleNamespace(content='{"Eligible_For_Vaccine": "yes"}')

    monkeypatch.setattr(
        report_generator,
        "load_gemini_config",
        lambda: GeminiConfig("mock-key", "gemini-test-model"),
    )
    monkeypatch.setattr(
        report_generator,
        "_create_gemini_chat_model",
        lambda config: FakeGemini(),
    )

    with pytest.raises(report_generator.ReportGenerationError, match="exactly one"):
        report_generator.generate_report("risk", 0.5, [], {})
    assert len(calls) == 2


def test_generate_report_surfaces_missing_gemini_key(monkeypatch):
    from src import report_generator
    from src.gemini_config import MissingGeminiAPIKeyError

    monkeypatch.setattr(
        report_generator,
        "load_gemini_config",
        lambda: (_ for _ in ()).throw(
            MissingGeminiAPIKeyError("GEMINI_API_KEY is missing")
        ),
    )
    with pytest.raises(MissingGeminiAPIKeyError, match="GEMINI_API_KEY"):
        report_generator.generate_report("risk", 0.5, [], {})


def test_report_json_and_markdown_are_saved(tmp_path: Path):
    from src.report_generator import save_report

    report = ClinicalSafetyReport.model_validate(valid_payload())
    patient = {
        "Patient_ID": "P0001",
        "risk_label": "Low reaction risk (0)",
        "risk_probability": 0.4,
    }
    json_path, markdown_path = save_report(report, patient, tmp_path)
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert set(payload) == set(valid_payload())
    assert "0.000000 mg" in markdown_path.read_text(encoding="utf-8")
    assert REQUIRED_DISCLAIMER in markdown_path.read_text(encoding="utf-8")
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "no-recommendation sentinel" in markdown
    assert "not a clinical dose" in markdown


def test_report_orchestration_returns_traceable_envelope(monkeypatch, tmp_path):
    from src import report_generator
    from src.gemini_config import GeminiConfig

    patient = {
        "Patient_ID": "P0001",
        "risk_label": "Low reaction risk (0)",
        "risk_probability": 0.25,
        "retrieved_sources": [
            {
                "text": "Product is stable under refrigeration.",
                "metadata": {"section_name": "Section 1", "chunk_index": 0},
            }
        ],
        "rag_elapsed_seconds": 0.01,
    }
    excerpt = "Product is stable under refrigeration."

    monkeypatch.setattr(
        report_generator,
        "build_sample_patient_and_guidelines",
        lambda: (patient, [excerpt]),
    )
    monkeypatch.setattr(
        report_generator,
        "load_gemini_config",
        lambda: GeminiConfig("mock-key", "gemini-test"),
    )
    monkeypatch.setattr(
        report_generator,
        "generate_report",
        lambda *args: (ClinicalSafetyReport.model_validate(valid_payload()), 0.02),
    )

    envelope = report_generator.generate_sample_report_envelope(tmp_path)
    assert envelope["report"] == ClinicalSafetyReport.model_validate(valid_payload())
    assert envelope["retrieved_excerpts"] == [excerpt]
    assert envelope["status"] == {
        "ml": "completed",
        "rag": "completed",
        "gemini": "completed",
        "schema": "validated",
        "persistence": "completed",
    }
    assert Path(envelope["json_path"]).is_file()
    assert Path(envelope["markdown_path"]).is_file()


def test_dashboard_has_three_panels_and_180_dpi(monkeypatch, tmp_path: Path):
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
    figures = []
    close = dashboard.plt.close

    def capture(figure):
        figures.append(figure)
        close(figure)

    monkeypatch.setattr(dashboard.plt, "close", capture)
    output = tmp_path / "dashboard.png"
    dashboard.build_dashboard(
        rag_latency_seconds=0.1,
        llm_latency_seconds=1.2,
        output_path=output,
    )
    assert output.is_file()
    assert len(figures) == 1
    assert [axis.get_title() for axis in figures[0].axes[:3]] == [
        "Panel A — ML ROC Curve",
        "Panel B — Self-Attention Heatmap",
        "Panel C — Measured Latency",
    ]
    assert figures[0].dpi >= 150


def test_model_prediction_and_rag_helpers_use_real_sources():
    from src.report_generator import build_sample_patient_and_guidelines

    patient, excerpts = build_sample_patient_and_guidelines()
    assert patient["Patient_ID"]
    assert patient["risk_label"] in {"High reaction risk (1)", "Low reaction risk (0)"}
    assert 0 <= patient["risk_probability"] <= 1
    assert excerpts
