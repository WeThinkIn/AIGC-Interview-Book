"""Float64 CPU reference for tiled attention and online softmax.

This is an inspectable numerical reference, not a GPU kernel or benchmark.
Inputs are single-head matrices. True in ``allowed`` means an allowed pair;
an entirely masked query produces zero. No dropout or backward is provided.
"""

from __future__ import annotations

import operator

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _matrix(value: ArrayLike, name: str) -> NDArray[np.float64]:
    array = np.asarray(value)
    if array.ndim != 2 or array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a two-dimensional real numeric array")
    result = np.asarray(array, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain finite values")
    return result


def _block_size(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive integer")
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if result <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return result


def online_attention(
    query: ArrayLike,
    key: ArrayLike,
    value: ArrayLike,
    *,
    allowed: ArrayLike | None = None,
    query_block: int = 32,
    key_block: int = 64,
) -> NDArray[np.float64]:
    """Compute softmax(Q K.T / sqrt(D)) V using bounded score tiles.

    Shapes: Q=(queries, D), K=(keys, D), V=(keys, value_dim).
    The optional boolean mask has exact shape (queries, keys), with no implicit
    causal alignment. Input conversion and a caller-supplied dense mask can
    themselves use memory; the score/probability tiles have bounded dimensions.
    All arithmetic, including the returned result, uses float64.
    """
    q = _matrix(query, "query")
    k = _matrix(key, "key")
    v = _matrix(value, "value")
    q_block = _block_size(query_block, "query_block")
    k_block = _block_size(key_block, "key_block")
    if q.shape[1] == 0 or q.shape[1] != k.shape[1]:
        raise ValueError("query and key must share a positive feature dimension")
    if k.shape[0] != v.shape[0] or v.shape[1] == 0:
        raise ValueError("key/value counts must match and value_dim must be positive")
    mask = None if allowed is None else np.asarray(allowed)
    if mask is not None and (
        mask.dtype != np.bool_ or mask.shape != (len(q), len(k))
    ):
        raise ValueError("allowed must be a boolean array of shape (queries, keys)")

    output = np.zeros((len(q), v.shape[1]), dtype=np.float64)
    scale = 1.0 / np.sqrt(q.shape[1])
    for q_start in range(0, len(q), q_block):
        q_end = min(q_start + q_block, len(q))
        rows = q_end - q_start
        maximum = np.full(rows, -np.inf)
        normalizer = np.zeros(rows)
        numerator = np.zeros((rows, v.shape[1]))
        for k_start in range(0, len(k), k_block):
            k_end = min(k_start + k_block, len(k))
            with np.errstate(over="raise", invalid="raise"):
                scores = (q[q_start:q_end] @ k[k_start:k_end].T) * scale
            if mask is not None:
                scores = np.where(mask[q_start:q_end, k_start:k_end], scores, -np.inf)

            next_maximum = np.maximum(maximum, scores.max(axis=1))
            # Empty prefixes use zero only as a safe subtraction origin.
            origin = np.where(np.isfinite(next_maximum), next_maximum, 0.0)
            rescale = np.exp(np.where(np.isfinite(maximum), maximum - origin, -np.inf))
            probabilities = np.exp(scores - origin[:, None])
            normalizer = rescale * normalizer + probabilities.sum(axis=1)
            numerator = (
                rescale[:, None] * numerator + probabilities @ v[k_start:k_end]
            )
            maximum = next_maximum

        denominator = np.where(normalizer > 0.0, normalizer, 1.0)
        output[q_start:q_end] = numerator / denominator[:, None]
    return output
