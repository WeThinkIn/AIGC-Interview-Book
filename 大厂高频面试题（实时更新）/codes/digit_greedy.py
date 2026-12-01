"""Largest nonnegative integer below a bound, using repeatable decimal digits."""

from collections.abc import Iterable


def largest_allowed_below(bound: int, digits: Iterable[int]) -> int | None:
    """Return max x < bound using only digits, or None if no such x exists.

    Digits may repeat. Multi-digit values cannot have a leading zero. Zero is a
    valid answer only if 0 belongs to digits. Inputs must be ordinary integers.
    """
    if type(bound) is not int:
        raise TypeError("bound must be an integer")
    supplied = tuple(digits)
    if any(type(digit) is not int or not 0 <= digit <= 9 for digit in supplied):
        raise ValueError("digits must contain integers from 0 through 9")
    allowed = sorted(set(supplied), reverse=True)
    if bound <= 0 or not allowed:
        return None

    # x < bound is equivalent to x <= bound - 1.
    target = str(bound - 1)
    length = len(target)
    prefix: list[int] = []

    def choose(limit: int, position: int) -> int | None:
        return next(
            (
                digit
                for digit in allowed
                if digit <= limit and (position > 0 or length == 1 or digit != 0)
            ),
            None,
        )

    def finish() -> int:
        suffix = [allowed[0]] * (length - len(prefix))
        return int("".join(map(str, prefix + suffix)))

    for position, character in enumerate(target):
        limit = int(character)
        selected = choose(limit, position)
        if selected is None:
            # Retract the nearest equal prefix digit that can be reduced.
            while prefix:
                previous = prefix.pop()
                smaller = choose(previous - 1, len(prefix))
                if smaller is not None:
                    prefix.append(smaller)
                    return finish()
            break
        prefix.append(selected)
        if selected < limit:
            return finish()
    else:
        return int("".join(map(str, prefix)))

    # No value of the same length exists.
    if length > 1 and allowed[0] != 0:
        return int(str(allowed[0]) * (length - 1))
    return 0 if 0 in allowed else None
