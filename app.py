"""Streamlit entry point for the analytics dashboard and interactive assistant."""

from __future__ import annotations

from pathlib import Path
import json
import time
from datetime import datetime, timezone

import streamlit as st
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.chatbot import render_chatbot
from src.dashboard import DEFAULT_DASHBOARD_PATH
from src.data_pipeline import PROJECT_ROOT
from src.attention import (
    DEFAULT_HEATMAP_PATH,
    base_counts,
    base_percentages,
    compare_rna_sequences,
    encode_sequence,
    gc_percentage,
    normalize_rna_sequence,
    rna_complement,
    rna_reverse_complement,
    self_attention,
)

st.set_page_config(
    page_title="Moderna mRNA-VIP",
    page_icon="💬",
    layout="wide",
)

st.markdown(
    """
    <style>
    [data-testid="stSidebar"] { background: linear-gradient(180deg,#062f4d 0%,#071d33 100%); }
    [data-testid="stSidebar"] * { color: #eef8f5; }
    .block-container { padding-top: 1.5rem; max-width: 1500px; }
    [data-testid="stMetric"] {
        background: #102f2b; border: 1px solid #315c54; border-radius: 12px;
        padding: 0.8rem; box-shadow: none;
    }
    [data-testid="stMetric"] label,
    [data-testid="stMetric"] [data-testid="stMetricLabel"],
    [data-testid="stMetric"] [data-testid="stMetricValue"],
    [data-testid="stMetric"] [data-testid="stMetricDelta"] {
        color: #f4fbf8 !important; opacity: 1 !important;
    }
    .nucleotide-composition-card {
        min-height: 118px; border-radius: 14px; border: 2px solid rgba(255,255,255,0.28);
        padding: 18px 14px; color: #071d33; text-align: center;
    }
    .nucleotide-composition-card .composition-label {
        font-size: 0.9rem; font-weight: 700; letter-spacing: 0.04em;
    }
    .nucleotide-composition-card .composition-count {
        font-size: 2rem; font-weight: 850; line-height: 1.1; margin: 5px 0;
    }
    .nucleotide-composition-card .composition-percent {
        font-size: 1rem; font-weight: 800;
    }
    .nucleotide-strip { display:flex; flex-wrap:wrap; gap:6px; margin:8px 0 16px 0; }
    .nucleotide-chip { width:34px; height:34px; display:inline-flex; align-items:center;
        justify-content:center; border-radius:7px; color:#071d33; font-weight:800; }
    .base-A { background:#e7a2a2; } .base-C { background:#a9c7ff; }
    .base-G { background:#9fd3b5; } .base-U { background:#ffd18a; }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_overview() -> None:
    st.title("Moderna mRNA-VIP")
    st.caption(
        "Clinical Safety Intelligence — Educational Engineering Platform"
    )
    st.markdown(
        """
        Explore an end-to-end learning platform for mRNA vaccine safety intelligence,
        combining tabular risk analysis, attention visualization, grounded knowledge
        retrieval, conversational assistance, and structured reporting.

        **Scope:** This is an educational engineering demonstration using synthetic
        and course-reference data. It is not medical advice, clinical decision support,
        or official regulatory guidance.
        """
    )

    columns = st.columns(3)
    with columns[0]:
        st.subheader("Model analysis")
        st.write(
            "View the held-out ROC curve, mRNA sequence attention, and pipeline-stage "
            "latency in Performance."
        )
    with columns[1]:
        st.subheader("Knowledge retrieval")
        st.write(
            "Explore the supplied educational mRNA reference in RAG Knowledge."
        )
    with columns[2]:
        st.subheader("Guided assistance")
        st.write(
            "Ask general questions or source-grounded questions in AI Chatbot."
        )


def _nucleotide_strip(sequence: str) -> str:
    chips = "".join(
        f'<span class="nucleotide-chip base-{base}">{base}</span>'
        for base in sequence
    )
    positions = "".join(
        f'<span style="display:inline-block;width:34px;text-align:center;color:#aeb9bc;font-size:11px;">{index}</span>'
        for index in range(1, len(sequence) + 1)
    )
    return f'<div class="nucleotide-strip">{chips}</div><div style="display:flex;flex-wrap:wrap;gap:6px;">{positions}</div>'


def _attention_figure(sequence: str, attention: np.ndarray, title: str = "Self-attention"):
    labels = [f"{base}\n{i}" for i, base in enumerate(sequence, start=1)]
    figure, axis = plt.subplots(figsize=(10, 7))
    sns.set_theme(style="white")
    sns.heatmap(
        attention,
        cmap="mako",
        square=True,
        xticklabels=labels,
        yticklabels=labels,
        cbar_kws={"label": "Attention weight"},
        ax=axis,
    )
    axis.set_title(title)
    axis.set_xlabel("Attending TO position")
    axis.set_ylabel("Attending FROM position")
    axis.tick_params(axis="x", labelrotation=45)
    figure.tight_layout()
    return figure


def render_sequence_analyzer() -> None:
    st.title("mRNA Sequence Attention Explorer")
    st.caption(
        "Interactive self-attention demonstration using A, C, G, and U."
    )
    st.warning(
        "Educational toy model: projection weights are randomly initialized and "
        "not trained biological parameters. Attention weights do not validate "
        "biological interactions or vaccine efficacy."
    )

    default_sequence = "ACGUACGUACGGCUA"
    if "sequence_input" not in st.session_state:
        st.session_state["sequence_input"] = default_sequence
    if "analyzed_sequence" not in st.session_state:
        st.session_state["analyzed_sequence"] = default_sequence
    if "selected_position" not in st.session_state:
        st.session_state["selected_position"] = 1

    control_left, control_right = st.columns([3, 1])
    with control_left:
        sequence_input = st.text_input(
            "Human mRNA sequence (5′ → 3′)",
            value=st.session_state["sequence_input"],
            max_chars=60,
        )
        st.session_state["sequence_input"] = sequence_input
    with control_right:
        st.write("")
        st.write("")
        load_default = st.button("Load default", use_container_width=True)
        analyze = st.button("Analyze", type="primary", use_container_width=True)
    if load_default:
        st.session_state["sequence_input"] = default_sequence
        st.session_state["analyzed_sequence"] = default_sequence
        st.session_state["selected_position"] = 1
        st.rerun()

    if analyze:
        try:
            sequence = normalize_rna_sequence(sequence_input)
        except ValueError as error:
            st.error(str(error))
            return
        st.session_state["analyzed_sequence"] = sequence
        if st.session_state["selected_position"] > len(sequence):
            st.session_state["selected_position"] = len(sequence)

    try:
        sequence = normalize_rna_sequence(st.session_state["analyzed_sequence"])
    except ValueError:
        return
    counts = base_counts(sequence)
    percentages = base_percentages(sequence)

    metric_columns = st.columns(5)
    metric_columns[0].metric("Sequence length", f"{len(sequence)} nt")
    metric_columns[1].metric("GC content", f"{gc_percentage(sequence):.1f}%")
    metric_columns[2].metric("A", f"{counts['A']} ({percentages['A']:.1f}%)")
    metric_columns[3].metric("C / G", f"{counts['C']} / {counts['G']}")
    metric_columns[4].metric("U", f"{counts['U']} ({percentages['U']:.1f}%)")

    st.subheader("5′ → 3′ validated sequence")
    st.markdown(_nucleotide_strip(sequence), unsafe_allow_html=True)

    comp, revcomp = rna_complement(sequence), rna_reverse_complement(sequence)
    comp_columns = st.columns(2)
    comp_columns[0].write(f"**RNA complement (5′ → 3′):** `{comp}`")
    comp_columns[1].write(f"**Reverse complement (3′ → 5′):** `{revcomp}`")

    attention, output = self_attention(encode_sequence(sequence), d_k=8)
    heatmap_columns = st.columns([3, 1])
    with heatmap_columns[0]:
        st.subheader("Self-attention across sequence positions")
        st.pyplot(_attention_figure(sequence, attention), use_container_width=True)
    with heatmap_columns[1]:
        st.subheader("Selected position")
        position = st.selectbox(
            "Query position",
            options=list(range(1, len(sequence) + 1)),
            index=min(st.session_state["selected_position"] - 1, len(sequence) - 1),
        )
        st.session_state["selected_position"] = position
        selected_row = attention[position - 1]
        st.metric(
            "Nucleotide",
            f"{sequence[position - 1]} at position {position}",
        )
        st.write(
            "A selected row is the query position attending to every target position."
        )
        row_sum = float(selected_row.sum())
        st.caption(f"Selected row sum: {row_sum:.6f}")
        distributions = [
            {
                "Target position": target,
                "Target nucleotide": sequence[target - 1],
                "Attention weight": float(selected_row[target - 1]),
            }
            for target in range(1, len(sequence) + 1)
        ]
        distributions.sort(key=lambda item: item["Attention weight"], reverse=True)
        st.dataframe(distributions, use_container_width=True, hide_index=True)

    st.subheader("Composition")
    composition = st.columns(4)
    colors = {"A": "#e7a2a2", "C": "#a9c7ff", "G": "#9fd3b5", "U": "#ffd18a"}
    for column, base in zip(composition, ("A", "C", "G", "U")):
        column.markdown(
            f"""
            <div class="nucleotide-composition-card" style="background:{colors[base]};">
              <div class="composition-label">{base} NUCLEOTIDE</div>
              <div class="composition-count">{counts[base]}</div>
              <div class="composition-percent">{percentages[base]:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("Two-sequence comparison")
    compare_a = st.text_input("First sequence", value="ACGUACGU", key="compare_a")
    compare_b = st.text_input("Second sequence", value="ACGAACGU", key="compare_b")
    if st.button("Compare sequences"):
        try:
            normalized_a = normalize_rna_sequence(compare_a)
            normalized_b = normalize_rna_sequence(compare_b)
        except ValueError as error:
            st.error(str(error))
        else:
            attention_a, _ = self_attention(encode_sequence(normalized_a), d_k=8)
            attention_b, _ = self_attention(encode_sequence(normalized_b), d_k=8)
            comparison = compare_rna_sequences(normalized_a, normalized_b)
            comparison_columns = st.columns(2)
            with comparison_columns[0]:
                st.pyplot(
                    _attention_figure(normalized_a, attention_a, "First sequence"),
                    use_container_width=True,
                )
            with comparison_columns[1]:
                st.pyplot(
                    _attention_figure(normalized_b, attention_b, "Second sequence"),
                    use_container_width=True,
                )
            st.write(
                f"Attention shapes: {attention_a.shape} and {attention_b.shape}; "
                "both use the same deterministic embeddings and Q/K/V matrices."
            )
            if comparison["equal_length"]:
                st.write(
                    f"Matches: {comparison['matches']} | "
                    f"Substitutions: {comparison['substitution_count']} | "
                    f"Identity: {comparison['identity_percentage']:.1f}%"
                )
                if comparison["substitutions"]:
                    st.dataframe(
                        comparison["substitutions"],
                        use_container_width=True,
                        hide_index=True,
                    )
            else:
                st.write(
                    f"Unequal lengths — character comparison identity: "
                    f"{comparison['identity_percentage']:.1f}%"
                )
                st.dataframe(
                    comparison["operations"],
                    use_container_width=True,
                    hide_index=True,
                )


def render_performance() -> None:
    st.title("Performance")
    st.caption(
        "Actual saved-model, self-attention, and pipeline measurements."
    )
    if DEFAULT_DASHBOARD_PATH.is_file():
        st.image(str(DEFAULT_DASHBOARD_PATH), use_container_width=True)
    else:
        st.warning(
            "The performance visualization is not currently available. "
            "Run `python -m src.dashboard` to generate it."

        )


@st.cache_resource
def _load_active_rag_collection():
    from src.rag_index import DEFAULT_STORE_PATH, load_full_context_index
    return load_full_context_index(DEFAULT_STORE_PATH)


def render_rag_knowledge() -> None:
    st.title("RAG Knowledge")
    st.caption(
        "Live retrieval testing against the active persisted v2 collection."
    )
    st.warning(
        "Retrieval uses the supplied course reference only. It is not official "
        "clinical or regulatory guidance."
    )
    presets = [
        "What are the ultra-low temperature storage requirements?",
        "How should temperature excursions be handled during transport?",
        "What dosing guidance applies to each age band?",
        "Which contraindications or precautions require secondary review?",
        "What adverse events must be documented or escalated?",
    ]
    if "rag_query_history" not in st.session_state:
        st.session_state["rag_query_history"] = []

    top_k = st.slider("Top-k chunks", min_value=1, max_value=5, value=3)
    preset = st.selectbox("Preset question", ["Custom question"] + presets)
    default_question = "" if preset == "Custom question" else preset
    question = st.text_input("RAG question", value=default_question)
    button_columns = st.columns(3)
    retrieve_clicked = button_columns[0].button("Search", type="primary")
    batch_clicked = button_columns[1].button("Run five presets")
    clear_clicked = button_columns[2].button("Clear history")
    if clear_clicked:
        st.session_state["rag_query_history"] = []

    queries = presets if batch_clicked else ([question] if retrieve_clicked else [])
    if queries:
        try:
            collection = _load_active_rag_collection()
            from src.rag_index import retrieve_guidelines_with_metadata
        except Exception as error:
            st.error(f"Could not reload the persisted RAG collection ({type(error).__name__}).")
        else:
            batch_rows = []
            for query_text in queries:
                if not query_text.strip():
                    st.error("Enter a nonempty RAG question.")
                    continue
                if top_k > collection.count():
                    st.error(
                        f"Top-k cannot exceed the active collection size of {collection.count()}."
                    )
                    break
                matches, elapsed = retrieve_guidelines_with_metadata(
                    collection,
                    query_text,
                    k=top_k,
                )
                timestamp = datetime.now(timezone.utc).isoformat()
                record = {
                    "timestamp": timestamp,
                    "question": query_text,
                    "top_k": top_k,
                    "result_count": len(matches),
                    "latency_seconds": float(elapsed),
                    "source_ids": [
                        match["metadata"].get("chunk_id", "")
                        for match in matches
                    ],
                }
                st.session_state["rag_query_history"].append(record)
                batch_rows.append(record)
                st.subheader(f"Question: {query_text}")
                st.caption(
                    f"{len(matches)} chunks returned | {elapsed:.6f} seconds "
                    f"| {elapsed * 1000:.1f} ms"
                )
                if not matches:
                    st.info("No useful retrieved evidence was returned.")
                for rank, match in enumerate(matches, start=1):
                    metadata = match["metadata"]
                    section = str(metadata.get("section_name", "Reference section")).strip().rstrip(":;- ")
                    st.markdown(
                        f"**{rank}. {metadata.get('source_filename', 'mrna_safety_guidelines.txt')} — "
                        f"{section}; chunk {metadata.get('chunk_index', 'unknown')}**"
                    )
                    st.write(match["text"])
                    distance = match.get("distance")
                    if isinstance(distance, (int, float)):
                        st.caption(
                            f"Cosine-space distance: {float(distance):.6f} "
                            "(lower distance means closer in vector space; not a probability)"
                        )

            if batch_rows:
                st.subheader("Query summary")
                st.dataframe(batch_rows, use_container_width=True, hide_index=True)
                reports_dir = PROJECT_ROOT / "outputs" / "reports"
                reports_dir.mkdir(parents=True, exist_ok=True)
                log_path = reports_dir / "rag_interactive_query_log.json"
                log_path.write_text(
                    json.dumps(st.session_state["rag_query_history"], indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                csv_path = reports_dir / "rag_interactive_query_summary.csv"
                import pandas as pd
                pd.DataFrame(batch_rows).to_csv(csv_path, index=False)
                download_columns = st.columns(2)
                download_columns[0].download_button(
                    "Download query log",
                    data=log_path.read_text(encoding="utf-8"),
                    file_name=log_path.name,
                    mime="application/json",
                )
                download_columns[1].download_button(
                    "Download CSV summary",
                    data=csv_path.read_text(encoding="utf-8"),
                    file_name=csv_path.name,
                    mime="text/csv",
                )

    if st.session_state["rag_query_history"]:
        st.subheader("Session query history")
        st.dataframe(
            st.session_state["rag_query_history"],
            use_container_width=True,
            hide_index=True,
        )


def render_reports() -> None:
    st.title("Reports")
    st.caption("Validated structured educational report exports.")
    st.markdown(
        "Generate a conservative educational report by scoring the first valid synthetic "
        "patient record, retrieving course-reference excerpts, and calling Gemini."
    )

    result_key = "sample_report_result"
    generating_key = "sample_report_generating"
    if result_key not in st.session_state:
        st.session_state[result_key] = None
    if generating_key not in st.session_state:
        st.session_state[generating_key] = False

    generate_button = st.button(
        "Generate Sample Report",
        type="primary",
        disabled=st.session_state[generating_key],
        use_container_width=True,
    )
    if generate_button:
        st.session_state[generating_key] = True
        try:
            with st.spinner(
                "Scoring sample record, retrieving guideline excerpts, "
                "and generating report..."
            ):
                from src.report_generator import generate_sample_report_envelope

                result = generate_sample_report_envelope()
            st.session_state[result_key] = result
        except Exception as error:
            from src.gemini_config import (
                GeminiServiceError,
                MissingGeminiAPIKeyError,
            )
            from src.report_generator import (
                ReportGenerationError,
                ReportRetrievalError,
            )
            if isinstance(error, MissingGeminiAPIKeyError):
                message = str(error)
            elif isinstance(error, ReportRetrievalError):
                message = str(error)
            elif isinstance(error, GeminiServiceError):
                message = str(error)
            elif isinstance(error, ReportGenerationError):
                message = str(error)
            else:
                message = f"Report generation failed ({type(error).__name__})."
            st.error(message)
        finally:
            st.session_state[generating_key] = False

    result = st.session_state[result_key]
    if result is None:
        st.info("Click Generate Sample Report to create a new validated report.")
        return

    report = result["report"]
    patient = result["patient"]
    st.success("Sample report generated, validated, and saved.")
    st.write(f"**Sample patient:** {patient['Patient_ID']}")
    st.write(f"**Model prediction:** {patient['risk_label']}")
    st.write(
        f"**Probability of high reaction risk (class 1):** "
        f"{patient['risk_probability']:.3%}"
    )
    st.write(
        f"**Predicted-class confidence:** "
        f"{patient.get('predicted_class_probability', 0.0):.3%}"
    )
    st.subheader("Validated report")
    st.write(f"**Eligible_For_Vaccine:** {report.Eligible_For_Vaccine}")
    st.write(f"**Recommended_Dose_mg:** {report.Recommended_Dose_mg:.6f} mg")
    st.caption(
        "The 0.000000 mg value is a no-recommendation sentinel, not a clinical dose."
    )
    st.markdown("**Reasoning steps**")
    for index, step in enumerate(report.Reasoning_Steps, start=1):
        st.write(f"{index}. {step}")

    st.subheader("Retrieved course-reference excerpts")
    st.caption(
        "Educational course-reference material; not official clinical or regulatory guidance."
    )
    for source in result["retrieved_sources"]:
        metadata = source.get("metadata", {})
        section = str(metadata.get("section_name", "Reference section")).strip().rstrip(":;- ")
        st.caption(
            f"{metadata.get('source_filename', 'mrna_safety_guidelines.txt')} — "
            f"{section}, "
            f"chunk {metadata.get('chunk_index', 'unknown')}"
        )
        st.write(source["text"])

    st.subheader("Disclaimer")
    st.warning(report.Disclaimer)

    json_path = Path(result["json_path"])
    markdown_path = Path(result["markdown_path"])
    if json_path.is_file() and markdown_path.is_file():
        columns = st.columns(2)
        columns[0].download_button(
            "Download JSON",
            data=json_path.read_bytes(),
            file_name=json_path.name,
            mime="application/json",
            key="sample_report_json_download",
        )
        columns[1].download_button(
            "Download Markdown",
            data=markdown_path.read_text(encoding="utf-8"),
            file_name=markdown_path.name,
            mime="text/markdown",
            key="sample_report_markdown_download",
        )


st.sidebar.title("Moderna mRNA-VIP")
page = st.sidebar.radio(
    "Navigate",
    (
        "Overview",
        "Performance",
        "Sequence Analyzer",
        "RAG Knowledge",
        "AI Chatbot",
        "Reports",
    ),
    label_visibility="collapsed",
)
if page == "Overview":
    render_overview()
elif page == "Performance":
    render_performance()
elif page == "Sequence Analyzer":
    render_sequence_analyzer()
elif page == "RAG Knowledge":
    render_rag_knowledge()
elif page == "AI Chatbot":
    render_chatbot()
elif page == "Reports":
    render_reports()
