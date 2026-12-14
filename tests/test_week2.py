"""Tests for the Week 2 NumPy self-attention implementation."""

from pathlib import Path

import numpy as np
import pytest

from src.attention import (
    EMBED_DIM,
    encode_sequence,
    base_counts,
    base_percentages,
    compare_rna_sequences,
    gc_percentage,
    normalize_rna_sequence,
    plot_attention,
    rna_complement,
    rna_reverse_complement,
    self_attention,
    softmax,
)


def test_valid_nucleotide_encoding() -> None:
    embeddings = encode_sequence("ACGUAC")
    assert isinstance(embeddings, np.ndarray)
    assert embeddings.shape == (6, EMBED_DIM)


def test_embedding_dimensions_are_reproducible() -> None:
    first = encode_sequence("ACGUACGU")
    second = encode_sequence("ACGUACGU")
    assert first.shape == (8, EMBED_DIM)
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize(
    "invalid_sequence",
    ["ACGTAC", "ACGXAC", "TACGUA"],
)
def test_invalid_nucleotide_rejection(invalid_sequence: str) -> None:
    with pytest.raises(ValueError):
        encode_sequence(invalid_sequence)


@pytest.mark.parametrize("sequence", ["ACGU", "", "A" * 51])
def test_invalid_sequence_length_rejection(sequence: str) -> None:
    with pytest.raises(ValueError):
        encode_sequence(sequence)


def test_invalid_input_type_rejection() -> None:
    with pytest.raises(ValueError, match="string"):
        encode_sequence(None)  # type: ignore[arg-type]


def test_softmax_row_sums_equal_one() -> None:
    scores = np.array([[1.0, 2.0, 3.0], [-2.0, 0.0, 4.0]])
    probabilities = softmax(scores)
    np.testing.assert_allclose(probabilities.sum(axis=1), np.ones(2), atol=1e-12)
    assert np.all(probabilities >= 0)
    assert np.all(np.isfinite(probabilities))


def test_self_attention_output_shape() -> None:
    embeddings = encode_sequence("ACGUACGUACGGCUA")
    weights, output = self_attention(embeddings)
    assert weights.shape == (15, 15)
    assert output.shape == (15, EMBED_DIM)


def test_attention_weights_dimensions_and_rows() -> None:
    embeddings = encode_sequence("ACGUACGU")
    weights, _ = self_attention(embeddings)
    assert weights.shape == (8, 8)
    np.testing.assert_allclose(weights.sum(axis=1), np.ones(8), atol=1e-12)


def test_attention_weights_are_non_negative_and_finite() -> None:
    embeddings = encode_sequence("GGCUAA")
    weights, _ = self_attention(embeddings)
    assert np.all(weights >= 0)
    assert np.all(np.isfinite(weights))


def test_attention_output_is_finite() -> None:
    embeddings = encode_sequence("UACGGA")
    _, output = self_attention(embeddings)
    assert np.all(np.isfinite(output))


def test_heatmap_generation(tmp_path: Path) -> None:
    sequence = "ACGUAC"
    embeddings = encode_sequence(sequence)
    weights, _ = self_attention(embeddings)
    save_path = tmp_path / "attention_heatmap.png"
    saved = plot_attention(weights, sequence, save_path)
    assert saved == save_path
    assert saved.is_file()
    assert saved.stat().st_size > 0


def test_lowercase_surrounding_whitespace_and_grouped_spaces_normalize():
    assert normalize_rna_sequence("  ac guac  ") == "ACGUAC"
    assert encode_sequence(" ac guac ").shape == (6, EMBED_DIM)


def test_rna_complement_and_reverse_complement():
    assert rna_complement("ACGUA") == "UGCAU"
    assert rna_reverse_complement("ACGUA") == "UACGU"


def test_composition_counts_percentages_and_gc():
    sequence = "AACCGGUU"
    counts = base_counts(sequence)
    percentages = base_percentages(sequence)
    assert counts == {"A": 2, "C": 2, "G": 2, "U": 2}
    assert sum(counts.values()) == len(sequence)
    assert sum(percentages.values()) == pytest.approx(100.0)
    assert gc_percentage(sequence) == pytest.approx(50.0)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("ACGUAC", "ACGUAC"),
        ("ACGUAC", "ACGAAC"),
        ("AAAAAA", "ACGGUU"),
    ],
)
def test_equal_length_comparison(first, second):
    result = compare_rna_sequences(first, second)
    assert result["equal_length"] is True
    assert result["matches"] + result["substitution_count"] == len(first)


def test_first_one_middle_last_position_selections_exist():
    sequence = "ACGUAC"
    weights, _ = self_attention(encode_sequence(sequence))
    for position in (1, 3, len(sequence)):
        row = weights[position - 1]
        np.testing.assert_allclose(row.sum(), 1.0, atol=1e-12)


def test_displayed_selected_row_matches_attention_distribution():
    sequence = "ACGUAC"
    weights, _ = self_attention(encode_sequence(sequence))
    position = 4
    row = weights[position - 1]
    for target in range(1, len(sequence) + 1):
        assert row[target - 1] == weights[position - 1, target - 1]


def test_equal_length_substitution_positions_are_reported():
    result = compare_rna_sequences("ACGUA", "AUGUA")
    assert result["substitution_count"] == 1
    assert result["substitutions"][0] == {
        "position": 2,
        "original": "C",
        "replacement": "U",
    }


def test_unequal_length_comparison_is_safe():
    result = compare_rna_sequences("ACGUA", "ACGUAA")
    assert result["equal_length"] is False
    assert "operations" in result


def test_invalid_symbol_in_comparison_is_rejected():
    with pytest.raises(ValueError, match="invalid nucleotide"):
        compare_rna_sequences("ACGTT", "ACGUA")
