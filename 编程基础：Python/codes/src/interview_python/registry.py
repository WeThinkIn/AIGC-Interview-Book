"""Explicit registration and validated dispatch, without dynamic code evaluation."""

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any


@dataclass(frozen=True, slots=True)
class Tool:
    parse: Callable[[Mapping[str, Any]], Any]
    call: Callable[[Any], Awaitable[Any]]


class Registry:
    """Build at startup, freeze, then share read-only; no runtime registration."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] | Mapping[str, Tool] = {}
        self._frozen = False

    def register(self, name: str, tool: Tool) -> None:
        if self._frozen:
            raise RuntimeError("registry is frozen")
        if not name or name in self._tools:
            raise ValueError("empty or duplicate tool name")
        assert isinstance(self._tools, dict)
        self._tools[name] = tool

    def freeze(self) -> None:
        self._tools = MappingProxyType(dict(self._tools))
        self._frozen = True

    async def invoke(self, name: str, arguments: Mapping[str, Any]) -> Any:
        if not self._frozen:
            raise RuntimeError("freeze registry before dispatch")
        tool = self._tools[name]
        return await tool.call(tool.parse(arguments))
