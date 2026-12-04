"""Maximum nonempty preferred-character interval; inclusive endpoints."""
from collections.abc import Container


def best_interval(text: str, preferred: Container[str]) -> tuple[int, int, int]:
    """Return (left, right, score), preferring earliest right, then earliest left.

    Each preferred character contributes +1; all others contribute -1.
    Empty input returns (0, -1, 0). Membership is assumed constant-time.
    """
    if not text:
        return 0, -1, 0
    current = best = 1 if text[0] in preferred else -1
    start = left = right = 0
    for index in range(1, len(text)):
        score = 1 if text[index] in preferred else -1
        if current < 0:
            current, start = score, index
        else:
            current += score
        if current > best:
            best, left, right = current, start, index
    return left, right, best
