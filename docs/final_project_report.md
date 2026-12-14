# Moderna mRNA-VIP — Final Project Report

## 1. Executive Summary

This internship project is an educational engineering demonstration that combines tabular classification, a NumPy self-attention implementation, local semantic retrieval, structured LLM reporting, a Matplotlib dashboard, and a Streamlit conversational interface. The supplied patient CSV contains 500 synthetic records. The supplied mRNA reference document explicitly describes itself as course material and must not be presented as real clinical or official regulatory guidance.

Weeks 1–3 have executable outputs from this workspace. The saved Week 1 pipeline selected Logistic Regression on its fixed stratified test split. Week 2 demonstrates the mathematical behavior of self-attention with fixed random embeddings and projections, not learned nucleotide relationships. Week 3 indexed the source with ChromaDB and performed five measured semantic searches. Both the Week 4 report generator and chatbot use Gemini. No Gemini key is configured in this workspace, so no live report, latency, or chatbot response is claimed here.

All model outputs and report schema fields are educational artifacts. This system must not diagnose, prescribe, make patient eligibility decisions, or guide actual vaccine treatment.

## 2. System Architecture

```text
data/patient_records.csv
    └── Week 1 clean + split + train
          └── outputs/risk_model.joblib ───────────────┐
                                                       │
data/mrna_safety_guidelines.txt                        │
    └── Week 3 chunk + local MiniLM embeddings         │
          └── persistent Chroma collections            │
                └── retrieved evidence ────────────────┼── Week 4 report
                                                       │      ├── Pydantic schema
                                                       │      └── Gemini API (optional)
Week 2 nucleotide input                                │
    └── NumPy embeddings + Q/K/V attention ────────────┼── Matplotlib dashboard
                                                       │
Streamlit application ─── Analytics Dashboard / AI Chatbot
                            ├── same Week 1/2/3 modules
                            └── Gemini API (user configured)
```

The mandatory dashboard is a single Matplotlib figure with three horizontal panels. The separate chatbot is an additional application feature and does not replace that figure or structured report requirements.

## 3. Week 1 — Machine-Learning Results

The supplied cleaned table has 500 rows. The model pipeline excludes `Patient_ID`, scales numerical features, one-hot encodes categorical features, and uses the same stratified 80/20 split (random state 42) for both classifiers. The saved complete pipeline includes preprocessing.

| Classifier | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.7100 | 0.7083 | 0.6939 | 0.7010 |
| Random Forest (200 trees) | 0.6900 | 0.6875 | 0.6735 | 0.6804 |

Logistic Regression was selected because its test F1-score was higher. Results are from the supplied synthetic educational data only and are not estimates of clinical performance.

## 4. Week 2 — Self-Attention Results

The NumPy implementation embeds the sample sequence `ACGUACGUACGGCUA` as a `(15, 8)` matrix. Reproducible Query, Key, and Value projections produce a `(15, 15)` attention matrix and `(15, 8)` output. The scaled dot-product calculation uses stable row-wise softmax, and all 15 attention rows were observed to sum to 1. The heatmap is saved at `outputs/figures/attention_heatmap.png`.

The embeddings and projection weights are initialized randomly and are not trained against biological data. The plotted attention does not show learned or meaningful genetic interactions.

## 5. Week 3 — RAG Results

The original UTF-8 source at `data/mrna_safety_guidelines.txt` was preserved. The initial local Chroma collection is named `mrna_safety_guidelines`, contains 3 documents, and uses the ONNX `all-MiniLM-L6-v2` embedding (384 dimensions). Its initial chunk token counts were 400, 400, and 198. The model tokenizer has a 256-token context, and the ONNX integration truncates inputs at that limit; consequently, the initial index must not be assumed to represent all tokens of its longer chunks.

The Week 4 implementation adds a separate versioned collection, `mrna_safety_guidelines_minilm256_v2`, using exact tokenizer offsets to create passages with up to 200 tokens and 40-token overlap so the complete source fits the embedding context. It does not replace the original collection. The collection was built and persisted with 8 chunks; a fresh query returned 3 excerpts in 0.1596 seconds. Stored chunk token counts range from 133 to 200, below MiniLM's 256-token limit.

Five actual searches on the original collection recorded:

| Query category | Latency (seconds) | Observed relevance |
|---|---:|---|
| Ultra-low storage | 0.183618 | Relevant |
| Refrigerated stability duration | 0.027900 | Relevant |
| Age-band dosing | 0.022793 | Partially relevant |
| Secondary clinical review | 0.026606 | Relevant |
| Adverse-event documentation/escalation | 0.023751 | Relevant |

All measured queries were under five seconds. The age-band question returned a passage whose beginning continued storage material before reaching the dosing section. A plausible cause is the coarse initial chunk size and small three-document collection, which limits ranking granularity.

## 6. Week 4 — LLM Report Status and Safety

Week 4 adds `ClinicalSafetyReport`, which enforces exactly five required fields and a fixed non-empty educational disclaimer. The generation prompt uses only the supplied synthetic patient record, actual Week 1 model output, and retrieved text. It explicitly prevents FDA-source misrepresentation and requests exact excerpt citations. Synthetic rows always produce conservative `false` eligibility and `0.0 mg`; no personal treatment decision is assigned. A helper performs the exact conversion `mcg / 1000 = mg`.

The generator implements one validation correction attempt, then raises a clear error if the second response remains invalid. Authentication, rate-limit, and network failures are separated from response-validation errors. API credentials are read from environment/`.env` or Google Colab Secrets and are never printed or written to report files.

**Live generation status:** no `GEMINI_API_KEY` was configured at verification time. Therefore `sample_report.json`, `sample_report.md`, and actual LLM-generation timing were not generated, and no live Gemini response or latency is claimed. Configure a key and run `python -m src.report_generator` to produce validated files.

## 7. Mandatory Matplotlib Dashboard

`src/dashboard.py` builds the required one-image, three-panel figure:

1. Week 1 held-out ROC curve and computed AUC.
2. Week 2 attention heatmap for the reproducible 15-base sequence.
3. RAG retrieval and LLM report-generation timing.

The ROC uses the saved model, held-out labels, and actual `predict_proba` scores. Retrieval timings come from the Week 3 JSON file. LLM timing is read only after a real report-generation call. When that timing does not exist, the panel states it is unavailable rather than displaying a fabricated value. The dashboard is written at 180 DPI to `outputs/figures/dashboard.png`.

Windows Application Control blocks Pandas native extensions before the real data/model dashboard path can run. The dashboard renderer was separately exercised with test inputs and saved a three-panel PNG whose embedded DPI is 180.0098; the real saved-model/CSV rendering remains unverified in this environment. Generate the data-backed image in an approved environment with `python -m src.dashboard`.

## 8. Additional Interactive Chatbot

The Streamlit application provides separate Analytics Dashboard and AI Chatbot navigation. The chat service stores chronological messages per Streamlit session, shows one welcome message at conversation start, supports explicit new/clear actions, and uses request IDs to prevent duplicate processing. General questions use ordinary conversational prompts; guideline and context-dependent follow-ups retrieve relevant excerpts. The safety instructions prohibit diagnosis, treatment, eligibility decisions, and personalized dose advice; guideline answers must distinguish the course reference from official guidance.

Automated report and chat tests use mock Gemini responses and consume no API credits. A real multi-turn integration check requires a configured Gemini key. Because no key was available at verification time, actual API report/chat answers and live conversation continuity have not been claimed.

The focused Week 4/chat/provider test run completed with 39 passed and 2 failures before their assertions because Windows Application Control blocked Pandas' `offsets` extension while importing the dashboard and actual sample-patient/RAG helper. The full `python -m pytest -v` run stopped during collection with 3 errors: Pandas' `offsets` DLL was blocked for Week 1/2, and gRPC's `cygrpc` DLL was blocked for Week 3. No tests were skipped or removed. `compileall` passed. The Gemini LangChain adapter constructed successfully with a test-only key and no network call. The saved model loaded under scikit-learn 1.9.1, but a real prediction could not be exercised because Pandas is blocked. The persistent Chroma collection could not be loaded because gRPC is blocked. A Streamlit server returned HTTP 200, but importing the app's dashboard module stopped on the same Pandas DLL error. Mocked report generation, schema/citation checks, exports, chatbot routing/history, and provider-integrity tests passed.

## 9. Limitations, Reproduction, and Future Work

### Limitations

- Week 1 records and model outputs are synthetic and unsuitable for clinical use.
- Week 2 values are random and untrained.
- The original Week 3 collection has the 256-token embedding context limitation; the separately versioned shorter-chunk collection addresses indexing truncation for future report/chat retrieval.
- LLM and chatbot features require a user-supplied Gemini credential.
- This Windows environment blocks Pandas `offsets` and gRPC `cygrpc` native extensions under Application Control. Consequently, the complete regression suite cannot finish collection; two focused integration tests fail before their assertions. The 39 other focused report/chat/provider tests pass. Dashboard rendering was verified with controlled test inputs, not with the real saved model/data.

### Reproduction

1. Install dependencies from `requirements.txt` in an approved Python environment.
2. Run `python -m src.data_pipeline`, then `python -m src.risk_model`.
3. Run `python -m src.attention` and `python -m src.rag_index`.
4. Configure local `.env` or Colab Secret `GEMINI_API_KEY`.
5. Run `python -m src.report_generator`, then `python -m src.dashboard`.
6. Start the interface with `streamlit run app.py`.
7. Run automated tests with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -v`. Mock-based tests do not call the Gemini API; run in an environment that permits Pandas and gRPC native extensions.

Future work could focus on safer evaluation using non-synthetic, appropriately governed data, richer retrieval metrics, and explicit human oversight. No clinical deployment is proposed.
