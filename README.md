# Moderna mRNA-VIP — Week 1

An educational tabular-data pipeline for exploring the supplied mRNA vaccine patient-record dataset and comparing traditional machine-learning classifiers. This project is not a medical diagnosis or clinical decision-making system.

## Week 1 objectives

- Validate and clean the required patient-record CSV, imputing only biomarker median and reaction-history mode.
- Explore the cleaned dataset and export EDA visualizations.
- Train Logistic Regression and Random Forest using the same stratified 80/20 split.
- Compare test-set metrics, select the higher-F1 model (Logistic Regression wins an exact tie), and save the complete preprocessing/model pipeline.

## Technologies

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Joblib, and Pytest.

## Dataset

Place the original `patient_records.csv` in `data/`. The required columns are `Patient_ID`, `Age`, `Biomarker_Level`, `Pre_Existing_Conditions`, `Vaccine_Dose_mcg`, `Prior_Reaction_History`, and `Reaction_Score`. `Reaction_Score` is binary: 0 is low reaction risk and 1 is high reaction risk. `Patient_ID` is retained in the cleaned data but excluded from model features.

The supplied source file was `data/patient_records (1).csv`; `data/patient_records.csv` is a direct copy of that original input for the standard pipeline path. No synthetic patient data is created.

## Installation

From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run the data-cleaning pipeline

```powershell
python -m src.data_pipeline
```

This writes `data/patient_records_clean.csv`. To use another original CSV, call `load_and_clean_data(input_path, output_path)` from `src.data_pipeline`.

## Run the ML training pipeline

```powershell
python -m src.risk_model
```

The command cleans the data, exports EDA figures, trains both models, prints the evaluation reports, selects the best model, and saves the outputs. Optional paths are supported with `--input`, `--cleaned-output`, and `--output-dir`.

The complete pipeline loaded from `outputs/risk_model.joblib` expects feature columns `Age`, `Biomarker_Level`, `Vaccine_Dose_mcg`, `Prior_Reaction_History`, and `Pre_Existing_Conditions`. `Patient_ID` and `Reaction_Score` are not model inputs.

## Run tests

```powershell
python -m pytest
```

## Model comparison and evaluation

Training metrics are calculated from the fixed random-state-42 stratified test split and written to `outputs/model_comparison.json`. The comparison file contains both models' accuracy, precision, recall, F1-score, classification report, confusion matrix, selected model, and a concise explanation based on the actual run. The summary below reflects the latest execution on the supplied data.

Latest run on the supplied 500-row dataset (100 stratified test records):

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.7100 | 0.7083 | 0.6939 | 0.7010 |
| Random Forest | 0.6900 | 0.6875 | 0.6735 | 0.6804 |

Logistic Regression was selected because its test F1-score was higher. These are educational holdout results, not clinical evidence.

## Generated files

- `data/patient_records_clean.csv` — validated, imputed records.
- `notebooks/01_data_eda.ipynb` — dataset summary and plots.
- `outputs/figures/` — EDA distributions/correlation/class balance, both models' classification reports and confusion matrices, and the selected-model report and confusion matrix.
- `outputs/model_comparison.json` — machine-readable results and model-selection explanation.
- `outputs/risk_model.joblib` — selected model together with its fitted preprocessing transformations.

# Week 2 — Deep Learning Self-Attention

## Objective

Implement the mathematical core of Transformer self-attention for an mRNA nucleotide sequence using NumPy. This module is an educational demonstration; it does not train a biological model or make medical predictions.

## Concepts implemented

- Four-base vocabulary: `A`, `C`, `G`, and `U`
- Reproducible 8-dimensional nucleotide embeddings
- Reproducible Query, Key, and Value projection matrices
- Numerically stable row-wise softmax
- Scaled dot-product self-attention
- Attention-weight verification
- A labeled mRNA attention heatmap
- An original technical explanation

## Technologies used

NumPy, Matplotlib, Seaborn, and Pytest. The implementation contains no prebuilt Transformer or attention library.

## Mathematical formula

```text
Attention(Q, K, V) = softmax((Q @ K.T) / sqrt(d_k)) @ V
```

Query represents what one sequence position seeks, Key represents what a position offers for comparison, and Value represents the information contributed by that position. Scaling by `sqrt(d_k)` moderates dot-product magnitude before softmax converts every row to probabilities.

## Run the attention mechanism

From the project root with the `.venv` interpreter activated:

```powershell
python -m src.attention
```

The sample is `ACGUACGUACGGCUA`. The command prints the embedding, projection, and attention shapes, verifies the row sums, and saves the heatmap at `outputs/figures/attention_heatmap.png`.

Sequence validation requires 5–50 characters containing only uppercase `A`, `C`, `G`, and `U`. The explicit 5-character minimum conflicts with the one-character example `ACGU` mentioned elsewhere in the handout, so the implementation follows the explicit minimum.

## Sequence Analyzer

The Streamlit **Sequence Analyzer** page uses the real NumPy implementation for custom A/C/G/U sequences. It validates 5–50 nucleotides, normalizes lowercase and grouped spaces, displays nucleotide composition and RNA complement/reverse-complement text, and calculates a real selected-position attention row. It also compares two sequences with deterministic shared Q/K/V parameters.

The heatmap is a toy, randomly initialized, non-trained educational attention demonstration. It does not prove a biological interaction or vaccine effect.

## Run Week 2 tests

```powershell
python -m pytest tests/test_week2.py -v
```

## Run the full regression suite

```powershell
python -m pytest
```

## Generated explanation

The technical explanation is in [docs/week2_self_attention_explanation.md](docs/week2_self_attention_explanation.md).

# Week 3 — Retrieval-Augmented Generation (RAG)

## Objective

Build a local retrieval pipeline over `data/mrna_safety_guidelines.txt` that chunks the supplied document, embeds it, persists dense vectors in ChromaDB, and retrieves semantically relevant text. Week 3 does not generate LLM answers.

## Architecture

The source document is split with tokenizer-aware 400-token target chunks and approximately 50-token overlap. Stable chunk IDs and metadata are stored with the original text in a persistent Chroma collection. Natural-language queries are embedded with the local `all-MiniLM-L6-v2` architecture and ranked by cosine similarity.

## Technologies

ChromaDB, ONNX Runtime through ChromaDB, NumPy, Hugging Face tokenizer utilities, and Pytest. The MiniLM embedding model runs locally and requires no API key.

## Source document

`data/mrna_safety_guidelines.txt` is the original supplied knowledge source. It contains storage, dosing, contraindication, warning, and adverse-event sections. It is loaded using UTF-8 and is never modified or replaced.

## Chunking strategy

Chunks target 300–500 tokens with approximately 50 tokens of overlap. The implementation validates actual token counts and explicitly identifies a short final remainder. The `all-MiniLM-L6-v2` model supports up to 256 tokens, so 400-token chunks are transparently truncated during embedding.

## ChromaDB collection

Collection name: `mrna_safety_guidelines`

Persistent location: `outputs/chroma_store/`

## Build or reload the index

```powershell
python -m src.rag_index
```

The command reuses the persistent collection when present and does not regenerate embeddings merely for reload. It also executes the five required questions and writes both reports.

## Execute a query

```python
from src.rag_index import load_existing_index, query_guidelines

collection = load_existing_index()
chunks, elapsed = query_guidelines(
    collection,
    "What adverse events must be documented or escalated?",
    k=3,
)
```

## Interactive RAG testing

The Streamlit **RAG Knowledge** page reloads the active `mrna_safety_guidelines_minilm256_v2` collection and accepts custom questions. It does not call Gemini. Users can choose top-k values, inspect exact retrieved text and metadata, run five preset queries, and download session query logs and CSV summaries. Retrieval distance is reported as cosine-space distance, not a probability.

## Run Week 3 tests

```powershell
python -m pytest tests/test_week3.py -v
```

Run all tests with:

```powershell
python -m pytest
```

## Generated output

- `outputs/chroma_store/` — persistent ChromaDB collection
- `outputs/reports/rag_retrieval_results.md` — five-query latency and relevance table
- `outputs/reports/rag_retrieval_results.json` — legacy three-document collection retrieval evidence
- `outputs/reports/rag_quality_audit.json` — active v2 five-query retrieval evidence
- `docs/week3_rag_explanation.md` — chunking, embedding, retrieval, and observed weakness analysis

# Week 4 — Structured Reports, Dashboard, and Chatbot

## Mandatory internship deliverables

Week 4 adds a five-field Pydantic report schema, a secure Gemini/LangChain report generator, and the required single Matplotlib figure with three horizontal panels: a test-set ROC curve, actual NumPy self-attention weights, and measured RAG/LLM latencies. It also adds a final portfolio report and a separate continuous-chat Streamlit feature.

The report intentionally sets eligibility to `false` and the dose to `0.0 mg` for synthetic educational rows. Source doses are given in micrograms; use `convert_mcg_to_mg` for explicit `1000 mcg = 1 mg` conversion. The supplied reference is educational and is not official FDA guidance.

## Secure Gemini setup

For local development, create a local `.env` file using the placeholders in `.env.example`, then enter your own key locally:

```text
GEMINI_API_KEY=your_secret_key
GEMINI_MODEL=gemini-3.5-flash-lite
```

The same Gemini configuration is used by report generation and the chatbot. `GEMINI_MODEL` is optional and defaults to `gemini-3.5-flash-lite`. In Google Colab, add `GEMINI_API_KEY` under Secrets. The application reads local environment variables/`.env` first and Colab Secrets second. API keys are never printed or written into generated reports. Never commit `.env`; `.gitignore` excludes it. No real `.env` is included in this repository.

## Run the sample report

```powershell
python -m src.report_generator
```

This loads a real sample row and the saved Week 1 model, retrieves supplied guideline excerpts from ChromaDB, calls the configured Gemini model, validates the response, and saves only a validated report. Output files are `outputs/reports/sample_report.json`, `outputs/reports/sample_report.md`, and timing metadata in `outputs/reports/sample_report_timing.json`. A Gemini API key is required for this command.

## Run the Matplotlib dashboard

```powershell
python -m src.dashboard
```

The image is `outputs/figures/dashboard.png`. It uses the actual saved Week 1 pipeline, held-out test split and prediction probabilities, and Week 2 attention calculation. RAG timing is read from the recorded Week 3 JSON. LLM timing is loaded only from report-generation timing metadata; if a report has not run, the dashboard clearly shows that the timing is unavailable instead of inventing a value.

## Run the Streamlit application

```powershell
streamlit run app.py
```

Use **Performance** to view the generated Matplotlib image and **AI Chatbot** for continuous general chat and guideline-grounded answers. Both report generation and chatbot responses use Gemini through `langchain-google-genai`. General educational questions use Gemini without requiring retrieval; questions about the supplied guidelines use the versioned `mrna_safety_guidelines_minilm256_v2` collection and cite retrieved section/chunk metadata. If the collection has no evidence, the chatbot says the reference does not cover the question. Conversation history, New Chat, and Clear Conversation remain scoped to the Streamlit session.

The application sidebar provides the five-page navigation: **Overview**, **Performance**, **RAG Knowledge**, **AI Chatbot**, and **Reports**. The chatbot reuses its Gemini model and persisted RAG collection across normal reruns and sends a bounded recent history window while preserving the full visible conversation. Stage timings are available in session state and are not used to claim live API performance improvements.

## Week 4 and chatbot tests

```powershell
python -m pytest tests/test_week4.py tests/test_chat_service.py -v
```

These tests mock Gemini calls and do not consume API credits. A live API check requires a valid Gemini credential.

Latest verification in this Windows workspace (Python 3.12.10): Week 1 and Week 2 completed with 21/21 tests passing. The combined Week 4, chatbot, Gemini-provider compatibility, and project-integrity run completed with 45 passing tests and 1 environment-blocked real-patient/RAG integration failure. The dashboard test now passes independently at 180 DPI after removing eager ChromaDB imports. The remaining blocked test imports ChromaDB and reaches Windows Application Control's gRPC `cygrpc` DLL block. No tests were removed or skipped. `compileall` passed. The saved pipeline loaded under scikit-learn 1.9.1 and the Week 1 suite verifies predictions. Mocked Gemini report, schema, citation, JSON/Markdown export, chatbot routing, conversation, provider-block normalization, and project-integrity tests passed. No live Gemini API call was performed.

## Reproduce the full project

1. Install requirements into a supported Python environment.
2. Run `python -m src.data_pipeline` and `python -m src.risk_model` for Week 1.
3. Run `python -m src.attention` for Week 2.
4. Run `python -m src.rag_index` for Week 3 indexing and retrieval reports.
5. Configure `GEMINI_API_KEY`, then run `python -m src.report_generator`.
6. Run `python -m src.dashboard`, then `streamlit run app.py`.
7. Run `python -m pytest tests/ -v`.

## Colab package

Run `python scripts/package_colab_bundle.py` to create `dist/mrna_vip_colab_bundle.zip`. The archive includes source, tests, data, the active ChromaDB index, trained model, required outputs, README, and `colab/Colab_Verify_and_Launch.ipynb`. It excludes virtual environments, caches, secrets, and old snapshot archives.

## Known limitations

- Week 1 data and risk scores are synthetic educational data and cannot support clinical decisions.
- Week 2 values are random and untrained.
- The original Week 3 Chroma MiniLM integration has a 256-token model limit, while original chunks are 400, 400, and 198 tokens. The versioned v2 index uses the exact MiniLM tokenizer to create shorter, overlapping passages and is separate from the original collection.
- Structured reports and chatbot responses require a valid user-provided Gemini API key. Automated API tests use mocked responses only.
- No live API credentials are expected in the test workspace; do not infer a live report, latency, or chatbot response from mocked tests.
- Python 3.12/3.15 native scientific-package DLL imports may be blocked by Windows Application Control in some environments; use an approved supported Python environment if regression test collection fails.
