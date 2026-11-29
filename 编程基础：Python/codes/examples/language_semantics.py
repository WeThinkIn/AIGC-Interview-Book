"""Run directly: python examples/language_semantics.py (stdlib only)."""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field
from functools import wraps
from typing import ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")


def traced(function: Callable[P, R]) -> Callable[P, R]:
    @wraps(function)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        return function(*args, **kwargs)

    return wrapper


@dataclass(slots=True)
class Request:
    tags: list[str] = field(default_factory=list)


def main() -> None:
    inner = [1]
    original = [inner, inner]
    shallow, deep = original.copy(), deepcopy(original)
    assert shallow is not original and shallow[0] is inner
    assert deep[0] is deep[1] and deep[0] is not inner
    left, right = Request(), Request()
    left.tags.append("a")
    assert not right.tags
    functions = [lambda value=value: value for value in range(3)]
    assert [function() for function in functions] == [0, 1, 2]
    assert isinstance(True, int) and type(True) is not int  # noqa: UP003 -- teach exact type
    view_data = bytearray(b"abcd")
    with memoryview(view_data) as view:
        view[1] = ord("Z")
        assert view_data == b"aZcd"
    print("language semantics: passed")


if __name__ == "__main__":
    main()
