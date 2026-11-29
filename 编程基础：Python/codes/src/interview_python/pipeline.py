"""Fixed workers and bounded queues; no task is created per input item."""

import asyncio
from collections.abc import AsyncIterable, Awaitable, Callable
from typing import TypeVar

T = TypeVar("T")
R = TypeVar("R")


async def run_pipeline(
    source: AsyncIterable[T],
    transform: Callable[[T], Awaitable[R]],
    sink: Callable[[int, R], Awaitable[None]],
    *,
    workers: int = 4,
    capacity: int = 8,
) -> None:
    """Deliver (input_index, result) in completion order to a serial sink.

    At most workers transforms run concurrently; each queue holds at most
    capacity entries. Total retained items are O(capacity + workers), assuming
    the source/transform/sink do not accumulate their own histories. On failure,
    TaskGroup cancels siblings and waits for cleanup. Already committed sink
    effects are NOT rolled back; use idempotent writes/checkpoints if needed.
    Caller owns source lifetime (use contextlib.aclosing for async generators).
    """
    if workers < 1 or capacity < 1:
        raise ValueError("workers and capacity must be positive")
    incoming: asyncio.Queue[tuple[int, T] | None] = asyncio.Queue(capacity)
    outgoing: asyncio.Queue[tuple[int, R] | None] = asyncio.Queue(capacity)

    async def produce() -> None:
        index = 0
        async for value in source:
            await incoming.put((index, value))
            index += 1
        for _ in range(workers):
            await incoming.put(None)

    async def work() -> None:
        while True:
            item = await incoming.get()
            try:
                if item is None:
                    await outgoing.put(None)
                    return
                index, value = item
                await outgoing.put((index, await transform(value)))
            finally:
                incoming.task_done()

    async def drain() -> None:
        finished = 0
        while finished < workers:
            item = await outgoing.get()
            try:
                if item is None:
                    finished += 1
                else:
                    await sink(*item)
            finally:
                outgoing.task_done()

    async with asyncio.TaskGroup() as group:
        group.create_task(produce(), name="producer")
        group.create_task(drain(), name="sink")
        for index in range(workers):
            group.create_task(work(), name=f"worker-{index}")
