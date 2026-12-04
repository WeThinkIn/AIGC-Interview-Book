"""Importable worker functions for spawn and interpreter pools."""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor


def sum_squares(stop: int) -> int:
    if stop < 0:
        raise ValueError("stop must be non-negative")
    return sum(value * value for value in range(stop))


def process_example() -> list[int]:
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("spawn")) as pool:
        return list(pool.map(sum_squares, [0, 10, 100], chunksize=1))


if __name__ == "__main__":
    print(process_example())
