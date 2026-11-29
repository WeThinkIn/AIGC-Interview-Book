"""Numerical kernels with explicit finite-input and memory contracts."""

import numpy as np
from numpy.typing import NDArray


def softmax(values: NDArray, *, axis: int = -1) -> NDArray[np.float64]:
    """Stable float64 softmax for finite nonempty reduction axes."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 0 or not -array.ndim <= axis < array.ndim:
        raise ValueError("axis does not select an array dimension")
    if array.shape[axis] == 0 or not np.isfinite(array).all():
        raise ValueError("require a nonempty reduction axis and finite values")
    shifted = array - array.max(axis=axis, keepdims=True)
    np.exp(shifted, out=shifted)
    shifted /= shifted.sum(axis=axis, keepdims=True)
    return shifted


def blocked_top1(
    matrix: NDArray, query: NDArray, *, block_rows: int = 4096
) -> tuple[int, float]:
    """Exact inner-product search by blocks; earliest row wins exact ties.

    Both arrays must be finite float32/float64 with the same dtype. Does not
    normalize vectors; cosine search requires normalization by the caller.
    Matrix may be mmap-backed. Extra storage is bounded by a block (including
    finite checks and any BLAS workspace), not a full n-row score vector.
    Floating-point reductions can vary slightly across BLAS implementations.
    """
    matrix = np.asarray(matrix)
    query = np.asarray(query)
    if block_rows < 1 or matrix.ndim != 2 or query.ndim != 1:
        raise ValueError("invalid block size or rank")
    if matrix.shape[0] == 0 or query.size == 0 or matrix.shape[1] != query.size:
        raise ValueError("empty input or incompatible dimensions")
    if (
        matrix.dtype not in (np.dtype("float32"), np.dtype("float64"))
        or matrix.dtype != query.dtype
    ):
        raise TypeError("matrix/query require matching float32 or float64 dtype")
    if not np.isfinite(query).all():
        raise ValueError("query must be finite")
    best_index, best_score = -1, float("-inf")
    for start in range(0, matrix.shape[0], block_rows):
        block = matrix[start : start + block_rows]
        if not np.isfinite(block).all():
            raise ValueError("matrix must be finite")
        with np.errstate(over="raise", invalid="raise"):
            scores = block @ query
        if not np.isfinite(scores).all():
            raise ValueError("inner product overflowed")
        local = int(np.argmax(scores))
        score = float(scores[local])
        if score > best_score:
            best_index, best_score = start + local, score
    return best_index, best_score
