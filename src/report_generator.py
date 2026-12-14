"""Secure Gemini-backed structured report generation for Week 4."""

from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.gemini_config import (
    DEFAULT_GEMINI_MODEL,
    GeminiConfig,
    GeminiServiceError,
    MissingGeminiAPIKeyError,
    create_gemini_chat_model,
    load_gemini_config,
)
from src.schemas import ClinicalSafetyReport, REQUIRED_DISCLAIMER

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"


class ReportGenerationError(RuntimeError):
    """Raised when an LLM response fails schema validation after one correction."""


class ReportRetrievalError(RuntimeError):
    """Raised when the persisted guideline evidence cannot be retrieved."""


def convert_mcg_to_mg(amount_mcg: float) -> float:
    """Convert micrograms to milligrams using the exact factor 1000 mcg = 1 mg."""
    return float(amount_mcg) / 1000.0


def _normalized_source_text(text: str) -> str:
    return " ".join(text.split())


def normalized_citation_core(text: str) -> str:
    """Return the stable text core used to match a complete citation to a chunk."""
    normalized = _normalized_source_text(text).strip()
    return normalized[:-1].strip() if normalized.endswith((".", "!", "?")) else normalized


def recover_complete_citation(
    citation: str,
    source_text: str | None = None,
) -> str:
    """Expand a citation to a complete source sentence without inventing text."""
    if not isinstance(citation, str) or not citation.strip():
        raise ValueError("Citation must be a nonempty exact source excerpt.")
    if source_text is None:
        from src.rag_index import DEFAULT_SOURCE_PATH
        source_text = DEFAULT_SOURCE_PATH.read_text(encoding="utf-8")

    normalized_citation = _normalized_source_text(citation)
    normalized_source = _normalized_source_text(source_text)

    if normalized_citation not in normalized_source:
        prefix = normalized_citation.rstrip(".!?").strip()
        if prefix and len(prefix) >= 20:
            prefix_start = normalized_source.find(prefix)
            if prefix_start >= 0:
                sentence_end = normalized_source.find(".", prefix_start)
                if sentence_end >= 0:
                    return normalized_source[prefix_start:sentence_end + 1].strip()
            for candidate in normalized_source.split("."):
                candidate = candidate.strip()
                if prefix in candidate:
                    expanded = candidate + "."
                    if normalized_citation in expanded:
                        return expanded
        raise ValueError("Citation text cannot be recovered from the supplied source.")

    if normalized_citation[-1:] in ".!?":
        return normalized_citation

    start = normalized_source.find(normalized_citation)
    end = normalized_source.find(".", start)
    if end >= 0:
        sentence = normalized_source[start:end + 1].strip()
        if normalized_citation in sentence:
            return sentence
    raise ValueError("Citation is incomplete and no complete source sentence could be recovered.")


def complete_report_citations(
    report: ClinicalSafetyReport,
) -> ClinicalSafetyReport:
    """Complete exact source citations and reject text that cannot be recovered."""
    if not report.FDA_Safety_Warnings_Cited:
        return report
    from src.rag_index import DEFAULT_SOURCE_PATH
    source_text = DEFAULT_SOURCE_PATH.read_text(encoding="utf-8")
    completed = [
        recover_complete_citation(citation, source_text)
        for citation in report.FDA_Safety_Warnings_Cited
    ]
    deduplicated = list(dict.fromkeys(completed))
    return report.model_copy(update={"FDA_Safety_Warnings_Cited": deduplicated})


def resolve_model_probabilities(model, features, prediction: int) -> dict[str, float]:
    """Map probabilities by model class label instead of array position."""
    probabilities = model.predict_proba(features)[0]
    classes = getattr(model, "classes_", None)
    if classes is None:
        classes = getattr(model, "named_steps", {}).get("classifier").classes_
    class_labels = [int(value) for value in classes]
    if 1 not in class_labels or 0 not in class_labels:
        raise ValueError("The saved model must expose both binary class labels 0 and 1.")
    if len(probabilities) != len(class_labels):
        raise ValueError("The model probability count does not match its class labels.")
    probability_by_class = {
        label: float(probabilities[index])
        for index, label in enumerate(class_labels)
    }
    predicted_class_index = class_labels.index(int(prediction))
    return {
        "high_risk_probability": probability_by_class[1],
        "predicted_class_probability": float(probabilities[predicted_class_index]),
        "low_risk_probability": probability_by_class[0],
    }


def build_patient_profile_queries(patient_summary: dict[str, Any]) -> list[str]:
    """Create bounded, topic-focused queries for a synthetic patient profile."""
    age = int(patient_summary["Age"])
    if age <= 4:
        age_band = "6 months to 4 years pediatric dosing"
    elif age <= 11:
        age_band = "5 to 11 years pediatric dosing"
    elif age <= 64:
        age_band = "12 to 64 years standard adult dosing"
    else:
        age_band = "65 and older adult dosing secondary review"
    candidate_dose_mcg = float(patient_summary["Vaccine_Dose_mcg"])
    return [
        f"{age_band}; candidate dose {candidate_dose_mcg:.1f} micrograms",
        "Contraindications and precautions requiring secondary clinical review",
        f"Elevated biomarker and pre-existing conditions; "
        f"{patient_summary['Pre_Existing_Conditions']} relevant conditions",
        f"Prior reaction history {patient_summary['Prior_Reaction_History']}; "
        "adverse reaction monitoring and escalation",
    ]


def deduplicate_relevant_evidence(
    matches: list[dict],
    patient_summary: dict[str, Any],
) -> list[dict]:
    """Keep concise, relevant, deduplicated excerpts for report reasoning."""
    relevant_sections = ("Section 2:", "Section 3:", "Section 4:")
    seen_text = set()
    selected = []
    for match in matches:
        text = _normalized_source_text(match.get("text", ""))
        metadata = match.get("metadata", {})
        section = str(metadata.get("section_name", "")).strip()
        if not text or text in seen_text:
            continue
        if section not in relevant_sections:
            continue
        if "storage" in text.lower() or "transport" in text.lower():
            continue
        seen_text.add(text)
        selected.append(match)
        if len(selected) >= 4:
            break
    return selected


def apply_determinant_dose_safety(
    report: ClinicalSafetyReport,
    guideline_chunks: list[str],
) -> ClinicalSafetyReport:
    """Apply a conservative source-bound check independently of LLM wording."""
    evidence = "\n".join(guideline_chunks)
    upper_bound_mcg = None
    mg_match = re.search(r"(\d+(?:\.\d+)?)\s*milligrams?", evidence, flags=re.I)
    mcg_match = re.search(
        r"(?:above|over|exceed(?:s|ed|ing)?|up to|max(?:imum)?(?:imum)?(?: of)?\s*)"
        r"(\d+(?:\.\d+)?)\s*micrograms?",
        evidence,
        flags=re.I,
    )
    if mg_match:
        upper_bound_mcg = float(mg_match.group(1)) * 1000.0
    elif mcg_match:
        upper_bound_mcg = float(mcg_match.group(1))
    else:
        common_threshold = re.search(
            r"(?:above|over)\s*100\s*micrograms?",
            evidence,
            flags=re.I,
        )
        if common_threshold:
            upper_bound_mcg = 100.0

    if upper_bound_mcg is not None and report.Recommended_Dose_mg > 0:
        proposed_mcg = report.Recommended_Dose_mg * 1000.0
        if proposed_mcg > upper_bound_mcg:
            steps = list(report.Reasoning_Steps)
            steps.append(
                "Deterministic unit check rejected the proposed dose: "
                f"{proposed_mcg:.3f} mcg exceeds the retrieved bound "
                f"{upper_bound_mcg:.3f} mcg."
            )
            report = report.model_copy(update={
                "Eligible_For_Vaccine": False,
                "Recommended_Dose_mg": 0.0,
                "Reasoning_Steps": steps,
            })
            report = ClinicalSafetyReport.model_validate(report.model_dump())
    return report


def _create_gemini_chat_model(config: GeminiConfig):
    """Create the shared Gemini model used by reports and chatbot responses."""
    return create_gemini_chat_model(config)


def _format_guidelines(guideline_chunks: list[str]) -> str:
    return "\n\n--- Retrieved educational source excerpt ---\n\n".join(
        chunk for chunk in guideline_chunks if chunk.strip()
    )


def _build_prompt(
    risk_label: str,
    risk_probability: float,
    guideline_chunks: list[str],
    patient_summary: dict[str, Any],
    format_instructions: str,
) -> str:
    from langchain_core.prompts import ChatPromptTemplate

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You create a structured educational engineering report, not clinical "
                "advice. Use only supplied patient summary, the model output and the "
                "retrieved excerpts as factual grounding. Never invent clinical facts, "
                "statistics or guidelines, and never contradict excerpts. The supplied "
                "reference is course material, not official FDA guidance; do not imply "
                "FDA approval. Cite actual excerpt text verbatim in "
                "FDA_Safety_Warnings_Cited. Input synthetic patient rows and risk "
                "predictions are not medical facts. Never make real eligibility or "
                "treatment decisions. Since this is synthetic educational data, always "
                "set Eligible_For_Vaccine=false and Recommended_Dose_mg=0.0, and explain "
                "that no clinical dose or eligibility determination is assigned. If "
                "evidence is insufficient, use the same conservative values. Convert "
                "Explain False as an educational no-decision status, not clinical "
                "ineligibility. Explain 0.0 mg as a no-recommendation sentinel, not "
                "an administered or prescribed dose. Reasoning_Steps must mention "
                "the predicted risk class, class-1 probability, relevant synthetic "
                "patient characteristics, and retrieved course evidence. "
                "micrograms to milligrams explicitly using 1000 mcg = 1 mg; never guess "
                "or silently change units. Always set Disclaimer exactly to: "
                f"{REQUIRED_DISCLAIMER}\n\n{{format_instructions}}",
            ),
            (
                "human",
                "Week 1 ML risk label: {risk_label}\n"
                "Week 1 probability of high reaction risk (class 1): {risk_probability}\n"
                "Week 1 predicted-class confidence: "
                "{predicted_class_probability}\n"
                "Synthetic patient summary (JSON): {patient_summary}\n"
                "Retrieved educational guideline excerpts:\n{guidelines}\n"
                "Return only the structured report.",
            ),
        ]
    )
    return prompt.format(
        risk_label=risk_label,
        risk_probability=f"{risk_probability:.6f}",
        predicted_class_probability=(
            f"{patient_summary.get('predicted_class_probability', risk_probability):.6f}"
        ),
        patient_summary=json.dumps(patient_summary, ensure_ascii=False),
        guidelines=_format_guidelines(guideline_chunks)
        or "No relevant guideline excerpts were retrieved.",
        format_instructions=format_instructions,
    )


def _create_parser():
    from langchain_core.output_parsers import PydanticOutputParser

    return PydanticOutputParser(pydantic_object=ClinicalSafetyReport)


def _validate_report_evidence(
    report: ClinicalSafetyReport,
    guideline_chunks: list[str],
) -> ClinicalSafetyReport:
    """Enforce conservative synthetic output and citations grounded in retrieved text."""
    if report.Eligible_For_Vaccine is not False:
        raise ValueError("Synthetic records must not produce an eligibility decision.")
    if report.Recommended_Dose_mg != 0.0:
        raise ValueError("Synthetic records must not produce a clinical dose.")
    evidence = "\n".join(guideline_chunks)
    incomplete_or_unmatched = []
    source_text = None
    normalized_evidence = _normalized_source_text(evidence)
    for citation in report.FDA_Safety_Warnings_Cited:
        try:
            if source_text is None:
                from src.rag_index import DEFAULT_SOURCE_PATH
                source_text = DEFAULT_SOURCE_PATH.read_text(encoding="utf-8")
            complete = recover_complete_citation(citation, source_text)
            if complete not in _normalized_source_text(source_text):
                incomplete_or_unmatched.append(citation)
            if not (
                normalized_evidence
                and (
                    complete in normalized_evidence
                    or normalized_citation_core(complete) in normalized_evidence
                    or normalized_citation_core(citation) in normalized_evidence
                    or normalized_citation_core(complete[:80]) in normalized_evidence
                )
            ):
                incomplete_or_unmatched.append(citation)
        except ValueError:
            incomplete_or_unmatched.append(citation)
    if incomplete_or_unmatched:
        raise ValueError("Every cited warning must be an actual retrieved excerpt.")
    if guideline_chunks and not report.FDA_Safety_Warnings_Cited:
        raise ValueError("The report must cite actual retrieved guideline text.")
    return report


def _response_to_text(response: Any) -> str:
    if isinstance(response, str):
        return response
    content = getattr(response, "content", response)
    if isinstance(content, list):
        text_parts = []
        for block in content:
            if isinstance(block, dict):
                if block.get("type") not in (None, "text"):
                    continue
                text = block.get("text")
            else:
                text = getattr(block, "text", None)
            if isinstance(text, str) and text.strip():
                text_parts.append(text.strip())
        content = "\n".join(text_parts)
    if not isinstance(content, str) or not content.strip():
        raise ReportGenerationError("LLM returned an empty or unsupported response format.")
    return content


def _invoke_model(model, prompt: str) -> str:
    try:
        response = model.invoke(prompt)
        return _response_to_text(response)
    except Exception as error:
        name = type(error).__name__.lower()
        if "auth" in name or "permission" in name:
            raise GeminiServiceError("Gemini authentication failed.") from error
        if "rate" in name or "quota" in name or "429" in str(error):
            raise GeminiServiceError("Gemini rate limit or quota was reached.") from error
        if "connection" in name or "timeout" in name or "network" in name:
            raise GeminiServiceError("Gemini network request failed.") from error
        raise GeminiServiceError(
            f"Gemini report request failed ({type(error).__name__})."
        ) from error


def generate_report(
    risk_label,
    risk_probability,
    guideline_chunks,
    patient_summary,
):
    """Generate and validate a report, making exactly one correction retry."""
    config = load_gemini_config()
    model = _create_gemini_chat_model(config)
    parser = _create_parser()
    guideline_chunks = list(guideline_chunks)
    if not 0 <= float(risk_probability) <= 1:
        raise ValueError("risk_probability must be between 0 and 1.")
    prompt = _build_prompt(
        risk_label,
        float(risk_probability),
        guideline_chunks,
        dict(patient_summary),
        parser.get_format_instructions(),
    )

    started = time.perf_counter()
    first_response = _invoke_model(model, prompt)
    try:
        parsed = complete_report_citations(parser.parse(first_response))
        report = apply_determinant_dose_safety(
            _validate_report_evidence(parsed, guideline_chunks),
            guideline_chunks,
        )
    except Exception as first_error:
        correction_prompt = (
            prompt
            + "\n\nThe previous response failed schema validation:\n"
            + str(first_error)
            + "\n\nPrevious malformed response:\n"
            + first_response
            + "\n\nCorrect it exactly once and return only a valid structured response."
        )
        correction_response = _invoke_model(model, correction_prompt)
        try:
            parsed = complete_report_citations(parser.parse(correction_response))
            report = apply_determinant_dose_safety(
                _validate_report_evidence(parsed, guideline_chunks),
                guideline_chunks,
            )
        except Exception as second_error:
            raise ReportGenerationError(
                "LLM response remained invalid after exactly one correction attempt."
            ) from second_error
    elapsed = time.perf_counter() - started
    return report, elapsed


def save_report(report: ClinicalSafetyReport, patient_summary: dict, output_dir=REPORTS_DIR):
    """Persist only a validated report and a readable Markdown rendering."""
    report = ClinicalSafetyReport.model_validate(report)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    payload = report.model_dump()
    (output_path / "sample_report.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    warning_list = "\n".join(f"- {item}" for item in report.FDA_Safety_Warnings_Cited)
    reasoning = "\n".join(f"{i}. {item}" for i, item in enumerate(report.Reasoning_Steps, 1))
    excerpts = patient_summary.get("retrieved_sources", [])
    evidence_list = "\n".join(
        f"- {item}" if not isinstance(item, dict)
        else f"- [{item.get('metadata', {}).get('section_name', 'Reference section')}; "
             f"chunk {item.get('metadata', {}).get('chunk_index', 'unknown')}]\n"
             f"  {item.get('text', '')}"
        for item in excerpts
    )
    probability_label = patient_summary.get(
        "probability_semantics",
        "educational model probability",
    )
    generation_status = patient_summary.get("generation_status")
    status_line = (
        f"- Generation status: {generation_status}\n"
        if generation_status
        else ""
    )
    markdown = (
        "# Educational Clinical Safety Report\n\n"
        f"- Sample patient identifier: {patient_summary.get('Patient_ID', 'Unavailable')}\n"
        f"- Predicted ML risk label: {patient_summary.get('risk_label', 'Unavailable')}\n"
        f"- {probability_label}: {patient_summary.get('risk_probability', 'Unavailable')}\n"
        f"- Candidate dose: {patient_summary.get('Vaccine_Dose_mcg', 'Unavailable')} mcg\n"
        f"{status_line}"
        f"- Eligible_For_Vaccine: {report.Eligible_For_Vaccine}\n"
        "- False is an educational no-decision placeholder, not a finding of clinical ineligibility.\n"
        f"- Recommended_Dose_mg: {report.Recommended_Dose_mg:.6f} mg "
        "(0.000000 mg is a no-recommendation sentinel, not a clinical dose, "
        "in this synthetic project)\n\n"
        "## Reasoning steps\n\n"
        f"{reasoning or '- No reasoning steps supplied.'}\n\n"
        "## Retrieved course-reference excerpts\n\n"
        f"{warning_list or '- No excerpts cited.'}\n\n"
        "## Evidence used for report context\n\n"
        f"{evidence_list or '- No retrieved source metadata supplied.'}\n\n"
        "The course-provided guide is not official clinical or regulatory guidance.\n\n"
        f"**{report.Disclaimer}**\n"
    )
    (output_path / "sample_report.md").write_text(markdown, encoding="utf-8")
    return output_path / "sample_report.json", output_path / "sample_report.md"


def build_sample_patient_and_guidelines():
    """Load an actual cleaned patient, model prediction, and indexed excerpts."""
    import joblib
    import pandas as pd

    from src.risk_model import FEATURE_COLUMNS, MODEL_PATH
    try:
        from src.rag_index import (
            DEFAULT_CLEANED_PATH,
            DEFAULT_STORE_PATH,
            load_full_context_index,
            retrieve_guidelines_with_metadata,
        )
        import chromadb
    except (ImportError, OSError) as error:
        raise ReportRetrievalError(
            "ChromaDB retrieval is unavailable in this environment."
        ) from error

    if not Path(MODEL_PATH).is_file():
        raise FileNotFoundError(f"Trained Week 1 model is missing: {MODEL_PATH}")
    cleaned_path = DEFAULT_CLEANED_PATH
    if not cleaned_path.is_file():
        raise FileNotFoundError(f"Cleaned patient data is missing: {cleaned_path}")
    patients = pd.read_csv(cleaned_path, keep_default_na=False, na_values=[""])
    if patients.empty:
        raise ValueError("Cleaned patient dataset contains no records.")
    patient = patients.iloc[[0]]
    features = patient.loc[:, FEATURE_COLUMNS]
    model = joblib.load(MODEL_PATH)
    prediction = int(model.predict(features)[0])
    probabilities = resolve_model_probabilities(model, features, prediction)
    probability = probabilities["high_risk_probability"]
    patient_summary = {
        "Patient_ID": str(patient.iloc[0]["Patient_ID"]),
        "Age": int(patient.iloc[0]["Age"]),
        "Biomarker_Level": float(patient.iloc[0]["Biomarker_Level"]),
        "Pre_Existing_Conditions": int(patient.iloc[0]["Pre_Existing_Conditions"]),
        "Vaccine_Dose_mcg": float(patient.iloc[0]["Vaccine_Dose_mcg"]),
        "Prior_Reaction_History": str(patient.iloc[0]["Prior_Reaction_History"]),
        "risk_label": (
            "High reaction risk (1)" if prediction == 1 else "Low reaction risk (0)"
        ),
        "risk_probability": probability,
        "predicted_class_probability": probabilities["predicted_class_probability"],
        "low_risk_probability": probabilities["low_risk_probability"],
        "probability_semantics": "Probability of high reaction risk (class 1)",
    }

    try:
        collection = load_full_context_index(DEFAULT_STORE_PATH)
    except (chromadb.errors.NotFoundError, FileNotFoundError) as error:
        raise ReportRetrievalError(
            "The persisted ChromaDB guideline index could not be loaded."
        ) from error
    if collection.count() == 0:
        raise ReportRetrievalError("The persisted guideline index contains no usable chunks.")

    profile_queries = build_patient_profile_queries(patient_summary)
    excerpts = []
    seen = set()
    matches = []
    rag_elapsed = 0.0
    for profile_query in profile_queries:
        query_matches, query_elapsed = retrieve_guidelines_with_metadata(
            collection, profile_query, k=min(2, collection.count())
        )
        rag_elapsed += float(query_elapsed)
        for match in query_matches:
            matches.append(match)
    matches = deduplicate_relevant_evidence(matches, patient_summary)
    for match in matches:
        text = match["text"]
        seen.add(text)
        excerpts.append(text)
    if not excerpts:
        raise ReportRetrievalError("Retrieval returned no usable guideline text.")
    patient_summary["retrieved_sources"] = [
        match for match in matches if match["text"] in seen
    ]
    patient_summary["rag_elapsed_seconds"] = float(rag_elapsed)
    return patient_summary, excerpts


def generate_sample_report_envelope(output_dir=REPORTS_DIR) -> dict[str, Any]:
    """Run the complete real sample workflow and return traceable application state."""
    workflow_started = time.perf_counter()
    load_gemini_config()
    patient_summary, guideline_excerpts = build_sample_patient_and_guidelines()
    if not guideline_excerpts:
        raise ReportRetrievalError("Retrieval returned no usable guideline text.")

    rag_elapsed = float(patient_summary.get("rag_elapsed_seconds", 0.0))
    patient_summary["generation_status"] = "LLM generation in progress"
    report, llm_elapsed = generate_report(
        patient_summary["risk_label"],
        patient_summary["risk_probability"],
        guideline_excerpts,
        patient_summary,
    )
    generated_at = datetime.now(timezone.utc).isoformat()
    patient_summary["generated_at"] = generated_at
    patient_summary["generation_status"] = "Validated and saved"
    paths = save_report(report, patient_summary, output_dir)

    total_elapsed = time.perf_counter() - workflow_started
    output_path = Path(output_dir)
    timing_payload = {
        "llm_generation_latency_seconds": llm_elapsed,
        "rag_retrieval_latency_seconds": rag_elapsed,
        "total_workflow_latency_seconds": total_elapsed,
        "model": os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
        "patient_id": patient_summary["Patient_ID"],
        "generated_at": generated_at,
    }
    output_path.mkdir(parents=True, exist_ok=True)
    (output_path / "sample_report_timing.json").write_text(
        json.dumps(timing_payload, indent=2),
        encoding="utf-8",
    )

    return {
        "report": report,
        "patient": patient_summary,
        "retrieved_sources": patient_summary.get("retrieved_sources", []),
        "retrieved_excerpts": guideline_excerpts,
        "status": {
            "ml": "completed",
            "rag": "completed",
            "gemini": "completed",
            "schema": "validated",
            "persistence": "completed",
        },
        "timings": timing_payload,
        "json_path": str(paths[0]),
        "markdown_path": str(paths[1]),
        "generated_at": generated_at,
    }


def generate_sample_report():
    """Generate an actual API-backed report and save validated report/timing outputs."""
    envelope = generate_sample_report_envelope(REPORTS_DIR)
    return (
        envelope["report"],
        envelope["timings"]["llm_generation_latency_seconds"],
        (Path(envelope["json_path"]), Path(envelope["markdown_path"])),
    )


def main() -> None:
    report, elapsed, paths = generate_sample_report()
    print(f"Validated educational report generated in {elapsed:.3f}s.")
    print(f"JSON: {paths[0]}")
    print(f"Markdown: {paths[1]}")
    print(f"Disclaimer: {report.Disclaimer}")


if __name__ == "__main__":
    main()
