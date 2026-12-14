"""Local RAG indexing and semantic retrieval for the mRNA safety guidelines."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Iterable

import chromadb
import numpy as np
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_PATH = PROJECT_ROOT / "data" / "mrna_safety_guidelines.txt"
DEFAULT_CLEANED_PATH = PROJECT_ROOT / "data" / "patient_records_clean.csv"
DEFAULT_STORE_PATH = PROJECT_ROOT / "outputs" / "chroma_store"
REPORTS_PATH = PROJECT_ROOT / "outputs" / "reports"
COLLECTION_NAME = "mrna_safety_guidelines"
FULL_CONTEXT_COLLECTION_NAME = "mrna_safety_guidelines_minilm256_v2"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
MODEL_MAX_SEQUENCE_LENGTH = 256
TARGET_CHUNK_TOKENS = 400
CHUNK_OVERLAP_TOKENS = 50
MIN_CHUNK_TOKENS = 300
MAX_CHUNK_TOKENS = 500


def load_source_document(doc_path: str | Path = DEFAULT_SOURCE_PATH) -> str:
    """Load and validate the supplied UTF-8 safety-guidelines document."""
    path = Path(doc_path)
    if not path.is_file():
        raise FileNotFoundError(f"Required RAG source document was not found: {path}")
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"RAG source document is empty: {path}")
    return text


def _get_tokenizer():
    """Use the exact MiniLM tokenizer when available, with a word tokenizer fallback."""
    try:
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        tokenizer_path = hf_hub_download(
            repo_id=EMBEDDING_MODEL_NAME,
            filename="tokenizer.json",
        )
        return Tokenizer.from_file(tokenizer_path)
    except Exception:
        return None


def count_tokens(text: str, tokenizer=None) -> int:
    """Count tokenizer tokens, transparently falling back to whitespace tokens."""
    if tokenizer is not None:
        return len(tokenizer.encode(text, add_special_tokens=False).ids)
    return len(text.split())


def section_name_for_text(text: str) -> str:
    """Identify the safety-guidelines section containing or preceding text."""
    section_match = text.rfind("Section ")
    if section_match >= 0:
        heading = text[section_match:].splitlines()[0]
        if heading.startswith("Section "):
            return heading
    return "Document Header"


def split_text_with_overlap(
    text: str,
    *,
    target_tokens: int = TARGET_CHUNK_TOKENS,
    overlap_tokens: int = CHUNK_OVERLAP_TOKENS,
) -> list[dict]:
    """Split text using tokenizer tokens and approximately 50-token overlap."""
    if target_tokens < MIN_CHUNK_TOKENS or target_tokens > MAX_CHUNK_TOKENS:
        raise ValueError("target_tokens must be between 300 and 500.")
    if overlap_tokens < 0 or overlap_tokens >= target_tokens:
        raise ValueError("overlap_tokens must be non-negative and smaller than target_tokens.")

    tokenizer = _get_tokenizer()
    section_starts = [
        "Section 1:",
        "Section 2:",
        "Section 3:",
        "Section 4:",
    ]
    chunks: list[dict] = []

    blocks = []
    current_section = "Document Header"
    section_start_positions = []
    for section_marker in section_starts:
        position = text.find(section_marker)
        if position >= 0:
            section_start_positions.append(position)
    section_start_positions.append(len(text))
    section_markers = [
        ("Document Header", 0),
    ]
    for marker in section_starts:
        position = text.find(marker)
        if position >= 0:
            section_markers.append((marker, position))
    section_markers.sort(key=lambda item: item[1])

    words = text.split()
    approx_words_per_token = 1.0
    step = max(1, target_tokens - overlap_tokens)
    current_word = 0
    chunk_index = 0
    while current_word < len(words):
        end_word = min(len(words), current_word + target_tokens)
        candidate_words = words[current_word:end_word]
        candidate = " ".join(candidate_words)

        if tokenizer is not None:
            encoding = tokenizer.encode(candidate, add_special_tokens=False)
            token_count = len(encoding.ids)
            if token_count > target_tokens:
                while candidate_words and len(
                    tokenizer.encode(" ".join(candidate_words), add_special_tokens=False).ids
                ) > target_tokens:
                    candidate_words.pop()
                candidate = " ".join(candidate_words)
                end_word = current_word + len(candidate_words)
            token_count = count_tokens(candidate, tokenizer)
        else:
            token_count = len(candidate_words)

        char_start = text.find(candidate_words[0]) if candidate_words else 0
        preceding_markers = [
            marker for marker, position in section_markers
            if position <= char_start
        ]
        section_name = preceding_markers[-1] if preceding_markers else "Document Header"

        chunks.append(
            {
                "text": candidate.strip(),
                "chunk_index": chunk_index,
                "token_count": token_count,
                "section_name": section_name,
            }
        )

        if end_word >= len(words):
            break
        overlap_word_count = overlap_tokens
        current_word = max(current_word + 1, end_word - overlap_word_count)
        chunk_index += 1

    return chunks


def validate_chunks(chunks: Iterable[dict]) -> dict:
    """Validate chunk token counts, overlap availability, and short final chunks."""
    chunk_list = list(chunks)
    if not chunk_list:
        raise ValueError("Document chunking produced no chunks.")

    token_counts = [int(chunk["token_count"]) for chunk in chunk_list]
    short_chunks = [
        (index, count)
        for index, count in enumerate(token_counts)
        if count < MIN_CHUNK_TOKENS
    ]
    oversized_chunks = [
        (index, count)
        for index, count in enumerate(token_counts)
        if count > MAX_CHUNK_TOKENS
    ]
    if oversized_chunks:
        raise ValueError(
            f"Chunks exceed the 500-token limit: {oversized_chunks}"
        )

    final_chunk_is_short = bool(short_chunks and short_chunks[-1][0] == len(chunk_list) - 1)
    unavoidable_short_final = final_chunk_is_short and len(token_counts) > 1
    if short_chunks and not unavoidable_short_final:
        raise ValueError(
            "Non-final chunks are below 300 tokens: "
            + str(short_chunks)
        )

    return {
        "token_counts": token_counts,
        "minimum": min(token_counts),
        "maximum": max(token_counts),
        "short_final_chunk": unavoidable_short_final,
        "overlap_tokens": CHUNK_OVERLAP_TOKENS,
    }


def stable_chunk_id(source_name: str, chunk_index: int, text: str) -> str:
    """Generate a deterministic document ID for one source chunk."""
    digest = hashlib.sha256(
        f"{source_name}:{chunk_index}:{text}".encode("utf-8")
    ).hexdigest()
    return f"{source_name}:{chunk_index}:{digest[:16]}"


def _embedding_function():
    """Create Chroma's local ONNX embedding function for all-MiniLM-L6-v2."""
    return ONNXMiniLM_L6_V2()


def get_or_create_collection(store_path: str | Path = DEFAULT_STORE_PATH):
    """Open or create the persistent ChromaDB collection."""
    path = Path(store_path)
    path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(path))
    return client, client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=_embedding_function(),
        metadata={"hnsw:space": "cosine"},
    )


def _full_context_tokenizer(embedding_function):
    """Load an untruncated copy of the exact cached MiniLM tokenizer."""
    from tokenizers import Tokenizer

    embedding_function._download_model_if_not_exists()
    tokenizer_path = (
        embedding_function.DOWNLOAD_PATH
        / embedding_function.EXTRACTED_FOLDER_NAME
        / "tokenizer.json"
    )
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


def split_full_context_chunks(
    text: str,
    tokenizer,
    *,
    chunk_tokens: int = 200,
    overlap_tokens: int = 40,
) -> list[dict]:
    """Split by exact MiniLM tokenizer offsets below its 256-token limit."""
    if not 1 <= chunk_tokens <= MODEL_MAX_SEQUENCE_LENGTH - 2:
        raise ValueError("chunk_tokens must leave room for MiniLM special tokens.")
    if not 0 <= overlap_tokens < chunk_tokens:
        raise ValueError("overlap_tokens must be less than chunk_tokens.")
    encoding = tokenizer.encode(text, add_special_tokens=False)
    offsets = [(start, end) for start, end in encoding.offsets if end > start]
    chunks = []
    start_token = 0
    step = chunk_tokens - overlap_tokens
    while start_token < len(offsets):
        end_token = min(start_token + chunk_tokens, len(offsets))
        char_start = offsets[start_token][0]
        char_end = offsets[end_token - 1][1]
        chunk_text = text[char_start:char_end]
        preceding_sections = [
            f"Section {number}:"
            for number in range(1, 5)
            if text.find(f"Section {number}:") >= 0
            and text.find(f"Section {number}:") <= char_start
        ]
        chunks.append(
            {
                "text": chunk_text,
                "chunk_index": len(chunks),
                "token_count": end_token - start_token,
                "section_name": preceding_sections[-1]
                if preceding_sections
                else "Document Header",
            }
        )
        if end_token == len(offsets):
            break
        start_token += step
    return chunks


def build_full_context_index(
    doc_path: str | Path = DEFAULT_SOURCE_PATH,
    store_path: str | Path = DEFAULT_STORE_PATH,
):
    """Build a versioned MiniLM collection whose chunks fit the model context."""
    source_path = Path(doc_path)
    text = load_source_document(source_path)
    embedding_function = _embedding_function()
    tokenizer = _full_context_tokenizer(embedding_function)
    chunks = split_full_context_chunks(text, tokenizer)
    texts = [chunk["text"] for chunk in chunks]
    embeddings = np.asarray(embedding_function(texts), dtype=np.float32)
    if embeddings.shape[0] != len(chunks) or not np.all(np.isfinite(embeddings)):
        raise RuntimeError("The versioned index has invalid or incomplete embeddings.")

    path = Path(store_path)
    path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(path))
    collection = client.get_or_create_collection(
        name=FULL_CONTEXT_COLLECTION_NAME,
        embedding_function=embedding_function,
        metadata={"hnsw:space": "cosine", "chunk_tokens": 200, "overlap_tokens": 40},
    )
    ids = [
        stable_chunk_id(source_path.name, chunk["chunk_index"], chunk["text"])
        for chunk in chunks
    ]
    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings.tolist(),
        metadatas=[
            {
                "source_filename": source_path.name,
                "chunk_id": ids[index],
                "section_name": chunk["section_name"],
                "chunk_index": chunk["chunk_index"],
                "embedding_model": EMBEDDING_MODEL_NAME,
                "chunk_version": "minilm256-v2",
                "token_count": chunk["token_count"],
            }
            for index, chunk in enumerate(chunks)
        ],
    )
    return chunks, collection, embeddings


def load_full_context_index(store_path: str | Path = DEFAULT_STORE_PATH):
    """Load the v2 collection if built; this never regenerates stored embeddings."""
    path = Path(store_path)
    if not path.is_dir():
        raise FileNotFoundError(f"Existing ChromaDB store was not found: {path}")
    client = chromadb.PersistentClient(path=str(path))
    return client.get_collection(
        name=FULL_CONTEXT_COLLECTION_NAME,
        embedding_function=_embedding_function(),
    )


def retrieve_guidelines_with_metadata(collection, question: str, k: int = 3):
    """Return actual text and metadata together, preserving similarity order."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a non-empty string.")
    if k <= 0 or collection.count() < k:
        raise ValueError(f"Collection must contain at least {k} documents.")
    started = time.perf_counter()
    result = collection.query(
        query_texts=[question.strip()],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    elapsed = time.perf_counter() - started
    return [
        {
            "text": document,
            "metadata": metadata or {},
            "distance": distance,
        }
        for document, metadata, distance in zip(
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
        )
    ], elapsed


def build_index(
    doc_path: str | Path = DEFAULT_SOURCE_PATH,
    store_path: str | Path = DEFAULT_STORE_PATH,
) -> tuple[list[dict], object, np.ndarray]:
    """Chunk the source, generate embeddings, and persist stable Chroma records."""
    source_path = Path(doc_path)
    text = load_source_document(source_path)
    chunks = split_text_with_overlap(text)
    validation = validate_chunks(chunks)
    print(f"Generated chunks: {len(chunks)}")
    print(f"Chunk token counts: {validation['token_counts']}")
    print(
        f"Token range: {validation['minimum']}–{validation['maximum']}; "
        f"target overlap: {CHUNK_OVERLAP_TOKENS}"
    )
    if validation["short_final_chunk"]:
        print("Documented: the final chunk is a short unavoidable remainder.")

    embedding_function = _embedding_function()
    texts = [chunk["text"] for chunk in chunks]
    embeddings = np.asarray(
        embedding_function(texts),
        dtype=np.float64,
    )
    if embeddings.shape[0] != len(chunks):
        raise RuntimeError("Embedding count does not equal chunk count.")
    if not np.all(np.isfinite(embeddings)):
        raise RuntimeError("Embedding vectors contain NaN or infinity.")
    print(f"Embedding dimensions: {embeddings.shape}")
    print(
        f"Embedding model maximum sequence length: {MODEL_MAX_SEQUENCE_LENGTH}; "
        "chunks exceeding this length are truncated during encoding."
    )

    client, collection = get_or_create_collection(store_path)
    ids = [
        stable_chunk_id(source_path.name, chunk["chunk_index"], chunk["text"])
        for chunk in chunks
    ]
    metadatas = [
        {
            "source_filename": source_path.name,
            "chunk_id": ids[index],
            "section_name": chunk["section_name"],
            "chunk_index": chunk["chunk_index"],
        }
        for index, chunk in enumerate(chunks)
    ]
    collection.upsert(
        ids=ids,
        embeddings=embeddings.tolist(),
        documents=texts,
        metadatas=metadatas,
    )
    print(f"ChromaDB collection '{COLLECTION_NAME}' document count: {collection.count()}")
    return chunks, collection, embeddings


def load_existing_index(store_path: str | Path = DEFAULT_STORE_PATH):
    """Reload a persistent collection without regenerating embeddings."""
    path = Path(store_path)
    if not path.is_dir():
        raise FileNotFoundError(f"Existing ChromaDB store was not found: {path}")
    client = chromadb.PersistentClient(path=str(path))
    try:
        return client.get_collection(
            name=COLLECTION_NAME,
            embedding_function=_embedding_function(),
        )
    except Exception as error:
        raise RuntimeError(
            f"Could not reload collection '{COLLECTION_NAME}' from {path}"
        ) from error


def query_guidelines(collection, question: str, k: int = 3):
    """Retrieve top-k chunks and measure semantic-search latency."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a non-empty string.")
    if not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer.")
    if collection.count() < k:
        raise ValueError(
            f"Collection contains {collection.count()} documents; cannot return k={k}."
        )

    start = time.perf_counter()
    result = collection.query(
        query_texts=[question.strip()],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    elapsed = time.perf_counter() - start
    chunk_strings = result["documents"][0]
    print(f"Retrieval time: {elapsed:.6f} seconds")
    return chunk_strings, elapsed


def _question_relevance(question: str, top_chunk: str) -> str:
    """A transparent qualitative label based on section keywords and question terms."""
    question_lower = question.lower()
    chunk_lower = top_chunk.lower()
    terms = set(question_lower.replace("?", "").split()) - {
        "what", "which", "how", "long", "can", "an", "are", "for", "the", "a"
    }
    overlap = sum(1 for term in terms if len(term) > 3 and term in chunk_lower)
    if overlap >= 2:
        return "Relevant"
    if overlap == 1:
        return "Partially relevant"
    return "Needs manual review"


def run_v2_quality_audit(store_path: str | Path = DEFAULT_STORE_PATH) -> dict:
    """Query the existing v2 collection and write the active-index quality audit."""
    collection = load_full_context_index(store_path)
    questions = [
        "What are the ultra-low temperature storage requirements for mRNA formulations?",
        "How long can an mRNA product remain refrigerated after removal from ultra-low storage?",
        "What dosing guidance applies to each age band?",
        "Which patient conditions require secondary clinical review?",
        "What adverse events must be documented or escalated?",
    ]
    records = []
    for question in questions:
        matches, elapsed = retrieve_guidelines_with_metadata(
            collection, question, k=min(3, collection.count())
        )
        top_text = matches[0]["text"] if matches else ""
        records.append({
            "section": (
                matches[0]["metadata"].get("section_name", "Document Header")
                if matches
                else "Document Header"
            ),
            "question": question,
            "latency_seconds": elapsed,
            "results": [
                {
                    "text": match["text"],
                    "metadata": match["metadata"],
                    "distance": match["distance"],
                }
                for match in matches
            ],
        })

    reports_path = Path(REPORTS_PATH)
    reports_path.mkdir(parents=True, exist_ok=True)
    destination = reports_path / "rag_quality_audit.json"
    destination.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "collection_name": collection.name,
        "document_count": collection.count(),
        "json_path": str(destination),
        "questions": records,
    }


def run_retrieval_report(
    doc_path: str | Path = DEFAULT_SOURCE_PATH,
    store_path: str | Path = DEFAULT_STORE_PATH,
) -> dict:
    """Build/reload the index and execute the five real test questions."""
    client, collection = get_or_create_collection(store_path)
    if collection.count() == 0:
        _, collection, _ = build_index(doc_path, store_path)

    questions = [
        "What are the ultra-low temperature storage requirements for mRNA formulations?",
        "How long can an mRNA product remain refrigerated after being removed from ultra-low temperature storage?",
        "What are the dosing guidelines for different age groups?",
        "Which patient conditions require secondary clinical review?",
        "What adverse events must be documented or escalated?",
    ]
    rows = []
    for question in questions:
        chunks, latency = query_guidelines(collection, question, k=3)
        top_chunk = chunks[0]
        relevance = _question_relevance(question, top_chunk)
        print(f"\nQuestion: {question}")
        printable_preview = top_chunk[:500].encode(
            "ascii",
            errors="replace",
        ).decode("ascii")
        print(f"Top chunk: {printable_preview}...")
        print(f"Latency: {latency:.6f} seconds; Relevance: {relevance}")
        rows.append(
            {
                "question": question,
                "top_retrieved_chunk": top_chunk,
                "latency_seconds": latency,
                "relevance": relevance,
                "below_5_seconds": latency < 5.0,
                "retrieved_chunks": chunks,
            }
        )

    reports_path = Path(REPORTS_PATH)
    reports_path.mkdir(parents=True, exist_ok=True)
    markdown_lines = [
        "# Legacy RAG Retrieval Results",
        "",
        "| Question | Top Retrieved Chunk | Latency (seconds) | Relevance |",
        "|---|---|---:|---|",
    ]
    for row in rows:
        top_preview = " ".join(row["top_retrieved_chunk"].split())
        top_preview = top_preview[:300].replace("|", "\\|")
        markdown_lines.append(
            f"| {row['question'].replace('|', '\\|')} | {top_preview} | "
            f"{row['latency_seconds']:.6f} | {row['relevance']} "
            f"(under 5 seconds: {'yes' if row['below_5_seconds'] else 'no'}) |"
        )
    (reports_path / "rag_retrieval_results.md").write_text(
        "\n".join(markdown_lines) + "\n",
        encoding="utf-8",
    )
    (reports_path / "rag_retrieval_results.json").write_text(
        json.dumps(
            {
                "collection_name": COLLECTION_NAME,
                "index_status": "legacy_historical",
                "embedding_model": EMBEDDING_MODEL_NAME,
                "document_count": collection.count(),
                "questions": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "document_count": collection.count(),
        "questions": rows,
        "markdown_path": str(reports_path / "rag_retrieval_results.md"),
        "json_path": str(reports_path / "rag_retrieval_results.json"),
    }


def main() -> None:
    """Reload the active v2 index and execute the five active quality-audit questions."""
    source_path = DEFAULT_SOURCE_PATH
    load_source_document(source_path)
    collection = load_full_context_index(DEFAULT_STORE_PATH)
    print(
        f"Reloaded active collection '{FULL_CONTEXT_COLLECTION_NAME}' "
        f"with {collection.count()} documents."
    )
    audit = run_v2_quality_audit(DEFAULT_STORE_PATH)
    print(f"Active v2 quality audit saved to: {audit['json_path']}")


if __name__ == "__main__":
    main()
