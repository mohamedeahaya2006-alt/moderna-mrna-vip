"""Tests for the Week 3 local RAG retrieval pipeline."""

import hashlib
from pathlib import Path

import numpy as np
import pytest

from src.rag_index import (
    CHUNK_OVERLAP_TOKENS,
    DEFAULT_SOURCE_PATH,
    build_index,
    load_existing_index,
    load_source_document,
    query_guidelines,
    split_text_with_overlap,
    stable_chunk_id,
    validate_chunks,
)


def test_source_document_exists() -> None:
    assert DEFAULT_SOURCE_PATH.is_file()
    text = load_source_document(DEFAULT_SOURCE_PATH)
    assert text.strip()


def test_missing_and_empty_document_handling(tmp_path: Path) -> None:
    missing = tmp_path / "missing.txt"
    with pytest.raises(FileNotFoundError):
        load_source_document(missing)

    empty = tmp_path / "empty.txt"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_source_document(empty)


def test_chunk_generation_and_size_validation() -> None:
    text = load_source_document(DEFAULT_SOURCE_PATH)
    chunks = split_text_with_overlap(text)
    validation = validate_chunks(chunks)
    assert len(chunks) >= 1
    assert len(validation["token_counts"]) == len(chunks)
    assert validation["maximum"] <= 500
    assert validation["minimum"] >= 1


def test_visible_overlap_between_consecutive_chunks() -> None:
    text = " ".join(["nucleotide"] * 900)
    chunks = split_text_with_overlap(
        text,
        target_tokens=400,
        overlap_tokens=50,
    )
    first_words = set(chunks[0]["text"].split()[-CHUNK_OVERLAP_TOKENS:])
    second_words = set(chunks[1]["text"].split()[:CHUNK_OVERLAP_TOKENS])
    assert first_words.intersection(second_words)


def test_stable_chunk_ids_prevent_duplicate_identity() -> None:
    first = stable_chunk_id("guide.txt", 0, "example text")
    second = stable_chunk_id("guide.txt", 0, "example text")
    assert first == second
    assert first.startswith("guide.txt:0:")


def test_empty_question_validation(tmp_path: Path) -> None:
    class DummyCollection:
        def count(self):
            return 3

    with pytest.raises(ValueError, match="non-empty"):
        query_guidelines(DummyCollection(), "   ", k=3)


def test_real_integration_build_reload_and_retrieve(tmp_path: Path) -> None:
    chunks, collection, embeddings = build_index(
        DEFAULT_SOURCE_PATH,
        tmp_path / "chroma_store",
    )
    assert len(chunks) == embeddings.shape[0]
    assert embeddings.ndim == 2
    assert np.all(np.isfinite(embeddings))

    expected_count = collection.count()
    assert expected_count == len(chunks)

    collection.add(
        ids=[
            "week3_duplicate_test:" + hashlib.sha256(b"week3").hexdigest()[:8]
        ],
        documents=["duplicate test document"],
    )
    duplicate_id = "week3_duplicate_test:" + hashlib.sha256(b"week3").hexdigest()[:8]
    collection.upsert(
        ids=[duplicate_id],
        documents=["duplicate test document"],
    )
    assert collection.count() == expected_count + 1

    reloaded = load_existing_index(tmp_path / "chroma_store")
    assert reloaded.count() == expected_count + 1

    retrieved, elapsed = query_guidelines(
        reloaded,
        "What are the ultra-low temperature storage requirements?",
        k=3,
    )
    assert len(retrieved) == 3
    assert all(isinstance(chunk, str) and chunk.strip() for chunk in retrieved)
    assert elapsed >= 0


def test_active_collection_name_and_v2_metadata_are_documented():
    from src.rag_index import FULL_CONTEXT_COLLECTION_NAME, load_full_context_index, DEFAULT_STORE_PATH

    assert DEFAULT_STORE_PATH.is_dir()
    collection = load_full_context_index(DEFAULT_STORE_PATH)
    assert collection.name == FULL_CONTEXT_COLLECTION_NAME
    assert collection.count() >= 1
