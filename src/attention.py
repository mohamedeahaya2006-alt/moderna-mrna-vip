"""NumPy implementation of a reproducible Transformer-style self-attention engine."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple
from difflib import SequenceMatcher

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

VOCAB = ["A", "C", "G", "U"]
EMBED_DIM = 8
MIN_SEQUENCE_LENGTH = 5
MAX_SEQUENCE_LENGTH = 50
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HEATMAP_PATH = PROJECT_ROOT / "outputs" / "figures" / "attention_heatmap.png"

_EMBEDDING_SEED = 42
_PROJECTION_SEED_Q = 100
_PROJECTION_SEED_K = 101
_PROJECTION_SEED_V = 102

_embedding_rng = np.random.default_rng(_EMBEDDING_SEED)
EMBEDDING_TABLE = _embedding_rng.normal(
    loc=0.0,
    scale=0.1,
    size=(len(VOCAB), EMBED_DIM),
).astype(np.float64)
_NUCLEOTIDE_TO_INDEX = {nucleotide: index for index, nucleotide in enumerate(VOCAB)}


def normalize_rna_sequence(sequence: str) -> str:
    """Normalize surrounding whitespace and permitted grouped spaces."""
    if not isinstance(sequence, str):
        raise ValueError("Sequence must be a string.")
    normalized = sequence.strip().upper().replace(" ", "")
    if not normalized:
        raise ValueError("Sequence must not be empty.")
    invalid = sorted(set(normalized) - set(VOCAB))
    if invalid:
        raise ValueError(
            "Sequence contains invalid nucleotide(s): "
            + ", ".join(repr(character) for character in invalid)
            + ". Only A, C, G, and U are accepted."
        )
    if not MIN_SEQUENCE_LENGTH <= len(normalized) <= MAX_SEQUENCE_LENGTH:
        raise ValueError(
            f"Sequence length must be between {MIN_SEQUENCE_LENGTH} and "
            f"{MAX_SEQUENCE_LENGTH} nucleotides."
        )
    return normalized


def encode_sequence(sequence: str) -> np.ndarray:
    """Convert an RNA sequence of A, C, G, and U into reproducible embeddings."""
    sequence = normalize_rna_sequence(sequence)

    indices = [_NUCLEOTIDE_TO_INDEX[nucleotide] for nucleotide in sequence]
    embeddings = EMBEDDING_TABLE[np.asarray(indices, dtype=np.int64)].copy()
    if embeddings.shape != (len(sequence), EMBED_DIM):
        raise RuntimeError("Embedding output has an unexpected shape.")
    return embeddings


def rna_complement(sequence: str) -> str:
    """Return the RNA complement in the same 5' to 3' direction."""
    normalized = normalize_rna_sequence(sequence)
    mapping = str.maketrans({"A": "U", "U": "A", "C": "G", "G": "C"})
    return normalized.translate(mapping)


def rna_reverse_complement(sequence: str) -> str:
    """Return the antiparallel RNA reverse complement (3' to 5')."""
    return rna_complement(sequence)[::-1]


def base_counts(sequence: str) -> dict[str, int]:
    """Return exact A/C/G/U counts for a normalized RNA sequence."""
    normalized = normalize_rna_sequence(sequence)
    return {base: normalized.count(base) for base in VOCAB}


def base_percentages(sequence: str) -> dict[str, float]:
    """Return unrounded base proportions multiplied by 100 for display."""
    counts = base_counts(sequence)
    length = sum(counts.values())
    if length == 0:
        return {base: 0.0 for base in VOCAB}
    return {base: (counts[base] * 100.0 / length) for base in VOCAB}


def gc_percentage(sequence: str) -> float:
    counts = base_counts(sequence)
    length = sum(counts.values())
    return 0.0 if length == 0 else 100.0 * (counts["G"] + counts["C"]) / length


def compare_rna_sequences(first: str, second: str) -> dict:
    """Compare RNA sequences by position for equal lengths or SequenceMatcher for unequal lengths."""
    first_normalized = normalize_rna_sequence(first)
    second_normalized = normalize_rna_sequence(second)
    if len(first_normalized) == len(second_normalized):
        substitutions = [
            {
                "position": index,
                "original": first_normalized[index - 1],
                "replacement": second_normalized[index - 1],
            }
            for index in range(1, len(first_normalized) + 1)
            if first_normalized[index - 1] != second_normalized[index - 1]
        ]
        matches = len(first_normalized) - len(substitutions)
        identity = 100.0 * matches / len(first_normalized)
        return {
            "equal_length": True,
            "matches": matches,
            "substitutions": substitutions,
            "substitution_count": len(substitutions),
            "identity_percentage": identity,
        }

    matcher = SequenceMatcher(
        None,
        first_normalized,
        second_normalized,
        autojunk=False,
    )
    operations = [
        {
            "operation": tag,
            "first_start": i1,
            "first_end": i2,
            "second_start": j1,
            "second_end": j2,
            "first_text": first_normalized[i1:i2],
            "second_text": second_normalized[j1:j2],
        }
        for tag, i1, i2, j1, j2 in matcher.get_opcodes()
        if tag != "equal"
    ]
    return {
        "equal_length": False,
        "operations": operations,
        "identity_percentage": 100.0 * matcher.ratio(),
    }


def softmax(x: np.ndarray) -> np.ndarray:
    """Return a numerically stable row-wise softmax for a NumPy array."""
    if not isinstance(x, np.ndarray):
        raise ValueError("softmax input must be a NumPy array.")
    if x.ndim < 1:
        raise ValueError("softmax input must have at least one dimension.")
    if not np.all(np.isfinite(x)):
        raise ValueError("softmax input contains NaN or infinity.")

    shifted = x - np.max(x, axis=-1, keepdims=True)
    exponentials = np.exp(shifted)
    normalizers = np.sum(exponentials, axis=-1, keepdims=True)
    if np.any(normalizers <= 0):
        raise RuntimeError("softmax encountered a zero normalizer.")
    return exponentials / normalizers


def generate_projection_matrices(
    input_dim: int,
    d_k: int = EMBED_DIM,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create reproducible small random matrices for Q, K, and V projections."""
    if not isinstance(input_dim, (int, np.integer)) or input_dim <= 0:
        raise ValueError("input_dim must be a positive integer.")
    if not isinstance(d_k, (int, np.integer)) or d_k <= 0:
        raise ValueError("d_k must be a positive integer.")

    input_dim = int(input_dim)
    d_k = int(d_k)
    projections = []
    for seed in (_PROJECTION_SEED_Q, _PROJECTION_SEED_K, _PROJECTION_SEED_V):
        rng = np.random.default_rng(seed)
        projections.append(
            rng.normal(
                loc=0.0,
                scale=0.1,
                size=(input_dim, d_k),
            ).astype(np.float64)
        )
    return projections[0], projections[1], projections[2]


def generate_qkv(
    X: np.ndarray,
    d_k: int = EMBED_DIM,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate Query, Key, and Value matrices from an embedding matrix."""
    if not isinstance(X, np.ndarray) or X.ndim != 2:
        raise ValueError("X must be a two-dimensional NumPy array.")
    w_q, w_k, w_v = generate_projection_matrices(X.shape[1], d_k)
    return X @ w_q, X @ w_k, X @ w_v


def self_attention(
    X: np.ndarray,
    d_k: int = EMBED_DIM,
) -> Tuple[np.ndarray, np.ndarray]:
    """Calculate scaled dot-product self-attention from scratch with NumPy."""
    if not isinstance(X, np.ndarray):
        raise ValueError("X must be a NumPy array.")
    if X.ndim != 2:
        raise ValueError("X must be a two-dimensional embedding matrix.")
    if X.shape[0] < 1 or X.shape[1] < 1:
        raise ValueError("X must contain at least one position and one feature.")
    if not isinstance(d_k, (int, np.integer)) or d_k <= 0:
        raise ValueError("d_k must be a positive integer.")
    if not np.all(np.isfinite(X)):
        raise ValueError("X contains NaN or infinity.")

    d_k = int(d_k)
    query, key, value = generate_qkv(X, d_k)

    scores = (query @ key.T) / np.sqrt(d_k)
    attention_weights = softmax(scores)
    output = attention_weights @ value

    assert np.allclose(attention_weights.sum(axis=1), 1.0)
    if attention_weights.shape != (X.shape[0], X.shape[0]):
        raise RuntimeError("Attention weights have an unexpected shape.")
    if output.shape != (X.shape[0], d_k):
        raise RuntimeError("Attention output has an unexpected shape.")
    if np.any(attention_weights < 0):
        raise RuntimeError("Attention weights contain negative probabilities.")
    if not np.all(np.isfinite(attention_weights)):
        raise RuntimeError("Attention weights contain NaN or infinity.")
    if not np.all(np.isfinite(output)):
        raise RuntimeError("Attention output contains NaN or infinity.")

    print(
        "Verified: attention weights have finite non-negative values "
        "and every row sums to 1."
    )
    return attention_weights, output


def plot_attention(
    attention_weights: np.ndarray,
    sequence: str,
    save_path: str | Path = DEFAULT_HEATMAP_PATH,
) -> Path:
    """Create and save a labeled heatmap of the sequence's attention weights."""
    if not isinstance(attention_weights, np.ndarray):
        raise ValueError("attention_weights must be a NumPy array.")
    if attention_weights.ndim != 2:
        raise ValueError("attention_weights must be a square matrix.")
    if attention_weights.shape[0] != attention_weights.shape[1]:
        raise ValueError("attention_weights must be square.")
    if attention_weights.shape[0] != len(sequence):
        raise ValueError("attention_weights dimensions must match sequence length.")
    if not np.all(np.isfinite(attention_weights)):
        raise ValueError("attention_weights contains NaN or infinity.")

    destination = Path(save_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    labels = [f"{base}\n{position}" for position, base in enumerate(sequence, start=1)]

    sns.set_theme(style="white")
    figure, axis = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        attention_weights,
        cmap="viridis",
        annot=False,
        cbar=True,
        square=True,
        xticklabels=labels,
        yticklabels=labels,
        ax=axis,
    )
    axis.set(
        title="mRNA Self-Attention Weights",
        xlabel="Attending TO position",
        ylabel="Attending FROM position",
    )
    axis.tick_params(axis="x", labelrotation=45)
    figure.tight_layout()
    figure.savefig(destination, dpi=150)
    plt.close(figure)
    return destination


def main() -> None:
    """Run the Week 2 NumPy self-attention demonstration."""
    sequence = "ACGUACGUACGGCUA"
    embeddings = encode_sequence(sequence)
    w_q, w_k, w_v = generate_projection_matrices(EMBED_DIM, EMBED_DIM)
    query = embeddings @ w_q
    key = embeddings @ w_k
    value = embeddings @ w_v

    print(f"Original sequence: {sequence}")
    print(f"Embedding matrix shape: {embeddings.shape}")
    print(
        f"Projection shapes: Q={query.shape}, K={key.shape}, "
        f"V={value.shape}"
    )

    attention_weights, output = self_attention(embeddings, d_k=EMBED_DIM)
    print(f"Attention matrix shape: {attention_weights.shape}")
    print(f"Attention output shape: {output.shape}")
    print(f"Attention row sums: {attention_weights.sum(axis=1)}")

    saved_path = plot_attention(attention_weights, sequence)
    print(f"Attention heatmap saved to: {saved_path}")


if __name__ == "__main__":
    main()
