# Week 3 — RAG Retrieval Explanation

Retrieval-Augmented Generation combines document search with a language-model answer stage. The active Week 3 implementation is the versioned `mrna_safety_guidelines_minilm256_v2` ChromaDB collection. It contains eight persisted chunks, uses the `all-MiniLM-L6-v2` embedding model, and stores each chunk with source filename, stable chunk ID, section name, chunk index, and chunk-version metadata.

The active implementation targets 200-token chunks with 40-token overlap. MiniLM's maximum sequence length is 256 tokens, including special-token overhead, so the 200-token target provides room for encoding overhead and avoids silently truncating complete passages. This intentionally differs from the project PRD's 300–500-token target. The deviation is transparent and justified by the embedding model's context limit rather than treated as PRD-compliant chunking.

Vector embeddings are dense 384-dimensional representations in this ChromaDB ONNX integration. Cosine similarity compares a question embedding with stored chunk embeddings. Retrieval latency is measured around only the collection query with `time.perf_counter()` and is excluded from index-building time.

The active v2 quality audit is `outputs/reports/rag_quality_audit.json`. Its five queries cover ultra-low storage, refrigerated stability, age-banded dosing, secondary clinical review, and adverse-event escalation. The latest measured latencies are 0.15065779999713413, 0.025892600002407562, 0.025445100000069942, 0.02646719999756897, and 0.023857399999542395 seconds, each below five seconds. Their arithmetic mean is 0.0504640199993446 seconds. The first storage result has a coarse `Document Header` section label, while the dosing and contraindication queries return `Section 2:` and `Section 3:` metadata.

The separate legacy `mrna_safety_guidelines` collection contains only three coarse documents and remains a historical artifact. Its `outputs/reports/rag_retrieval_results.json` and markdown report describe that legacy collection. The chatbot and report generator use the active eight-chunk v2 collection, and the dashboard also uses the v2 quality audit rather than the legacy retrieval report.

Known limitations include coarse header metadata for the first long section, overlap-related passage repetition, and semantic ranking that does not prove clinical relevance. Retrieved text must still be inspected and cited by exact section/chunk metadata. The supplied source is course reference material and is not official clinical or regulatory guidance.
