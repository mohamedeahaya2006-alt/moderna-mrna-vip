"""Build the mandatory three-panel Matplotlib clinical-safety dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import auc, roc_curve

from src.attention import encode_sequence, self_attention
from src.data_pipeline import PROJECT_ROOT
from src.risk_model import MODEL_PATH, split_data

DEFAULT_DASHBOARD_PATH = PROJECT_ROOT / "outputs" / "figures" / "dashboard.png"
REPORTS_PATH = PROJECT_ROOT / "outputs" / "reports"
RAG_QUALITY_AUDIT_PATH = REPORTS_PATH / "rag_quality_audit.json"
REPORT_TIMING_PATH = REPORTS_PATH / "sample_report_timing.json"
DEFAULT_SEQUENCE = "ACGUACGUACGGCUA"


def _read_retrieval_latency(report_path: str | Path = RAG_QUALITY_AUDIT_PATH) -> float:
    """Read and validate the active v2 five-query retrieval audit."""
    path = Path(report_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Active RAG quality audit was not found: {path}. "
            "The legacy RAG retrieval report is not a v2 timing source."
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"RAG quality audit is malformed JSON: {path}") from error
    if not isinstance(payload, list):
        raise ValueError(
            "RAG quality audit must be a root-level JSON list of five query records."
        )

    latencies = []
    questions = set()
    for index, record in enumerate(payload, start=1):
        if not isinstance(record, dict):
            raise ValueError(f"RAG quality audit record {index} must be a JSON object.")
        question = record.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"RAG quality audit record {index} has no nonempty question.")
        normalized_question = " ".join(question.split()).strip().lower()
        if normalized_question in questions:
            raise ValueError(f"RAG quality audit contains duplicate question: {question}")
        questions.add(normalized_question)

        value = record.get("latency_seconds")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                f"RAG quality audit latency for {question} must be a numeric value."
            )
        latency = float(value)
        if not np.isfinite(latency):
            raise ValueError(f"RAG quality audit latency for {question} must be finite.")
        if latency <= 0:
            raise ValueError(f"RAG quality audit latency for {question} must be positive.")
        if latency >= 5.0:
            raise ValueError(
                f"RAG quality audit latency for {question} must be below 5 seconds."
            )
        latencies.append(latency)

    if len(questions) < 5:
        raise ValueError(
            "RAG quality audit must contain at least five distinct questions."
        )
    return float(np.mean(latencies))


def _read_llm_generation_latency(report_path: str | Path = REPORT_TIMING_PATH):
    """Read the latest successful Gemini report-generation timing, if available."""
    path = Path(report_path)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Report timing file is malformed JSON: {path}") from error
    if not isinstance(payload, dict):
        raise ValueError("Report timing file must be a JSON object.")
    value = payload.get("llm_generation_latency_seconds")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Report timing file has no valid llm_generation_latency_seconds.")
    latency = float(value)
    if not np.isfinite(latency) or latency < 0:
        raise ValueError("Gemini report-generation latency must be finite and nonnegative.")
    return latency


def _load_roc_data(
    model_path: str | Path = MODEL_PATH,
    cleaned_path: str | Path | None = None,
):
    if cleaned_path is None:
        cleaned_path = PROJECT_ROOT / "data" / "patient_records_clean.csv"
    data = pd.read_csv(cleaned_path, keep_default_na=False, na_values=[""])
    _, x_test, _, y_test = split_data(data, test_size=0.2, random_state=42)
    model = joblib.load(model_path)
    scores = model.predict_proba(x_test)[:, 1]
    return y_test, scores


def build_dashboard(
    *,
    rag_latency_seconds: float | None = None,
    llm_latency_seconds: float | None = None,
    model_path: str | Path = MODEL_PATH,
    cleaned_path: str | Path | None = None,
    retrieval_report_path: str | Path | None = None,
    output_path: str | Path = DEFAULT_DASHBOARD_PATH,
) -> Path:
    """Render ML ROC, actual self-attention, and observed pipeline latencies."""
    if llm_latency_seconds is not None and llm_latency_seconds < 0:
        raise ValueError("LLM latency cannot be negative.")
    if rag_latency_seconds is None:
        report_path = retrieval_report_path or RAG_QUALITY_AUDIT_PATH
        rag_latency_seconds = _read_retrieval_latency(report_path)
    if rag_latency_seconds < 0:
        raise ValueError("RAG latency cannot be negative.")

    labels, scores = _load_roc_data(model_path, cleaned_path)
    fpr, tpr, _ = roc_curve(labels, scores)
    roc_auc = auc(fpr, tpr)

    attention, _ = self_attention(encode_sequence(DEFAULT_SEQUENCE))
    positions = [
        f"{base}\n{i}" for i, base in enumerate(DEFAULT_SEQUENCE, start=1)
    ]

    sns.set_theme(style="whitegrid")
    figure, axes = plt.subplots(
        1, 3, figsize=(18, 6), dpi=180, constrained_layout=True
    )
    figure.suptitle(
        "Moderna mRNA-VIP — Clinical Safety Intelligence Dashboard",
        fontsize=17,
        fontweight="bold",
    )

    axes[0].plot(fpr, tpr, color="#1464a5", linewidth=2, label=f"AUC = {roc_auc:.3f}")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    axes[0].set(
        title="Panel A — ML ROC Curve",
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    axes[0].legend(loc="lower right")

    heatmap = sns.heatmap(
        attention,
        cmap="viridis",
        xticklabels=positions,
        yticklabels=positions,
        cbar=True,
        ax=axes[1],
    )
    heatmap.set(
        title="Panel B — Self-Attention Heatmap",
        xlabel="Attending TO position",
        ylabel="Attending FROM position",
    )
    axes[1].tick_params(axis="x", labelrotation=45, labelsize=7)
    axes[1].tick_params(axis="y", labelrotation=0, labelsize=7)

    if llm_latency_seconds is None:
        axes[2].bar(
            ["Active v2 RAG\nmean (5 queries)"],
            [rag_latency_seconds],
            color="#168a72",
        )
        axes[2].text(
            0.5,
            0.88,
            "LLM generation: not recorded\n(API report generation has not run)",
            transform=axes[2].transAxes,
            ha="center",
            va="top",
            fontsize=9,
        )
    else:
        axes[2].bar(
            [
                "Active v2 RAG\nmean (5 queries)",
                "Latest Gemini\nreport generation",
            ],
            [rag_latency_seconds, llm_latency_seconds],
            color=["#168a72", "#d78027"],
        )
    axes[2].set(
        title="Panel C — Measured Latency",
        ylabel="Seconds",
    )
    axes[2].tick_params(axis="x", labelrotation=15)

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return destination


def main() -> None:
    llm_latency = _read_llm_generation_latency(REPORT_TIMING_PATH)
    destination = build_dashboard(llm_latency_seconds=llm_latency)
    print(f"Dashboard saved to: {destination}")


if __name__ == "__main__":
    main()
