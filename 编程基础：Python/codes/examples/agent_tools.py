"""A bounded, deterministic tool loop; it does not contact an LLM."""

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from interview_python.registry import Registry, Tool


@dataclass(frozen=True, slots=True)
class AddArgs:
    a: int
    b: int


def parse_add(arguments: Mapping[str, Any]) -> AddArgs:
    if set(arguments) != {"a", "b"} or any(type(arguments[k]) is not int for k in ("a", "b")):
        raise ValueError("expected exactly two integer fields: a and b")
    if any(abs(arguments[k]) > 10**12 for k in ("a", "b")):
        raise ValueError("integer exceeds demonstration limit")
    return AddArgs(**arguments)


async def add(arguments: AddArgs) -> int:
    return arguments.a + arguments.b


async def main() -> None:
    registry = Registry()
    registry.register("add", Tool(parse_add, add))
    registry.freeze()
    # Real planners supply calls, but dispatch still validates name and args.
    calls = [{"id": "call-1", "name": "add", "arguments": {"a": 2, "b": 3}}]
    async with asyncio.timeout(2):
        for call in calls[:4]:
            result = await registry.invoke(call["name"], call["arguments"])
            print({"tool_call_id": call["id"], "result": result})


if __name__ == "__main__":
    asyncio.run(main())
