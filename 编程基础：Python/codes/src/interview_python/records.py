"""Bounded JSONL input, strict JSON objects, and lazy batching."""

import json
import math
from collections.abc import Iterable, Iterator
from itertools import islice
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar("T")


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON number: {value}")


def _finite_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("JSON number exceeds finite float range")
    return result


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def strict_loads(text: str | bytes) -> dict[str, Any]:
    """Reject duplicate keys, non-standard numbers, and non-object root values.

    This is a format contract, not a sandbox or a schema validator. Callers must
    bound input size before calling and validate field meanings afterwards.
    """
    value = json.loads(
        text,
        parse_constant=_reject_constant,
        parse_float=_finite_float,
        object_pairs_hook=_unique_object,
    )
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def iter_jsonl(path: Path, *, max_line_bytes: int = 1_048_576) -> Iterator[dict[str, Any]]:
    """Read one UTF-8 object per non-empty line; the limit includes the newline.

    An oversized line fails before materializing its remainder. The generator
    owns its file: exhaust it, close it, or use contextlib.closing on early exit.
    """
    if max_line_bytes < 1:
        raise ValueError("max_line_bytes must be positive")
    with path.open("rb") as stream:
        line_number = 0
        while raw := stream.readline(max_line_bytes + 1):
            line_number += 1
            if len(raw) > max_line_bytes:
                raise ValueError(f"{path.name}:{line_number}: line exceeds byte limit")
            if not raw.strip():
                continue
            try:
                yield strict_loads(raw.decode("utf-8"))
            except (ValueError, RecursionError) as exc:
                raise ValueError(f"{path.name}:{line_number}: invalid JSON object") from exc


def batched(items: Iterable[T], size: int) -> Iterator[tuple[T, ...]]:
    """Yield batches of at most size; Python 3.11-compatible itertools recipe."""
    if size < 1:
        raise ValueError("size must be positive")
    iterator = iter(items)
    while batch := tuple(islice(iterator, size)):
        yield batch


def text_chunks(text: str, *, size: int, overlap: int = 0) -> Iterator[tuple[int, int, str]]:
    """Yield character-offset chunks; offsets are code points, not tokenizer IDs."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("require size > 0 and 0 <= overlap < size")
    for start in range(0, len(text), size - overlap):
        end = min(start + size, len(text))
        yield start, end, text[start:end]
        if end == len(text):
            break
