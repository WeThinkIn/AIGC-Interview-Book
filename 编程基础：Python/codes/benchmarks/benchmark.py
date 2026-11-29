"""Reproducible local comparisons, not cross-hardware or global rankings."""

import argparse
import gc
import json
import math
import platform
import random
import statistics
import sys
import time
import tracemalloc
from collections import deque
from pathlib import Path

from interview_python.algorithms import stable_topk


def sorted_topk(values, k):
    def rank(pair):
        index, value = pair
        score = float(value)
        if not math.isfinite(score):
            raise ValueError("score must be finite")
        return -score, index

    return [value for _, value in sorted(enumerate(values), key=rank)[:k]]


def drain_list(size):
    queue = list(range(size))
    total = 0
    while queue:
        total += queue.pop(0)
    return total


def drain_deque(size):
    queue = deque(range(size))
    total = 0
    while queue:
        total += queue.popleft()
    return total


def materialized_reduce(size):
    rows = [{"value": index} for index in range(size)]
    return sum(row["value"] for row in rows)


def streaming_reduce(size):
    rows = ({"value": index} for index in range(size))
    return sum(row["value"] for row in rows)


def measure(candidates, *, rounds, seed):
    expected = next(iter(candidates.values()))()
    for function in candidates.values():
        assert function() == expected
    samples = {name: [] for name in candidates}
    rng = random.Random(seed)
    names = list(candidates)
    for _ in range(rounds):
        rng.shuffle(names)
        for name in names:
            gc.collect()
            started = time.perf_counter_ns()
            result = candidates[name]()
            elapsed = time.perf_counter_ns() - started
            assert result == expected
            samples[name].append(elapsed / 1e6)
    records = {}
    for name, function in candidates.items():
        gc.collect()
        tracemalloc.start()
        result = function()
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert result == expected
        records[name] = {
            "samples_ms": samples[name],
            "median_ms": statistics.median(samples[name]),
            "min_ms": min(samples[name]),
            "max_ms": max(samples[name]),
            "python_traced_peak_bytes": peak,
        }
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("benchmark-results.json"))
    parser.add_argument("--rounds", type=int, default=9)
    arguments = parser.parse_args()
    if arguments.rounds < 3:
        parser.error("at least three rounds are required")
    rng = random.Random(20261128)
    values = [float(rng.randrange(100_000)) for _ in range(200_000)]
    results = []
    for k in (20, 20_000, 180_000):
        candidates = {
            "auto": lambda k=k: stable_topk(values, k, score=float),
            "heap": lambda k=k: stable_topk(values, k, score=float, strategy="heap"),
            "sort": lambda k=k: sorted_topk(values, k),
        }
        results.append(
            {
                "case": "stable_topk",
                "n": len(values),
                "k": k,
                "results": measure(candidates, rounds=arguments.rounds, seed=k),
            }
        )
    results.append(
        {
            "case": "queue_drain",
            "n": 40_000,
            "results": measure(
                {"list": lambda: drain_list(40_000), "deque": lambda: drain_deque(40_000)},
                rounds=arguments.rounds,
                seed=42,
            ),
        }
    )
    results.append(
        {
            "case": "record_reduction",
            "n": 200_000,
            "results": measure(
                {
                    "materialized": lambda: materialized_reduce(200_000),
                    "streaming": lambda: streaming_reduce(200_000),
                },
                rounds=arguments.rounds,
                seed=43,
            ),
        }
    )
    output = {
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "rounds": arguments.rounds,
        "seed": 20261128,
        "method": "correctness equality; one warmup; shuffled order; gc before timed run; perf_counter_ns; memory measured separately",
        "limits": "tracemalloc reports Python-traced allocations, not RSS or GPU memory; synthetic single-process local loads; no universal speed claim",
        "cases": results,
    }
    arguments.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for case in results:
        print(
            case["case"],
            case.get("k", ""),
            {name: round(result["median_ms"], 3) for name, result in case["results"].items()},
        )


if __name__ == "__main__":
    main()
