"""Small-input enumeration references; output size may be exponential."""

from __future__ import annotations


def subsets(values):
    """Values must be distinct and hashable; include the empty subset."""
    if len(set(values)) != len(values):
        raise ValueError("values must be distinct")
    result = [[]]
    for value in values:
        result += [part + [value] for part in result]
    return result


def phone_combinations(digits):
    letters = {
        str(index): value
        for index, value in enumerate(
            ("abc", "def", "ghi", "jkl", "mno", "pqrs", "tuv", "wxyz"), 2
        )
    }
    if any(digit not in letters for digit in digits):
        raise ValueError("digits must be in 2..9")
    if not digits:
        return []
    result = [""]
    for digit in digits:
        result = [prefix + letter for prefix in result for letter in letters[digit]]
    return result


def palindrome_partitions(text):
    length = len(text)
    palindrome = [[False] * length for _ in range(length)]
    for left in range(length - 1, -1, -1):
        for right in range(left, length):
            palindrome[left][right] = text[left] == text[right] and (
                right - left < 2 or palindrome[left + 1][right - 1]
            )
    result, path = [], []

    def visit(start):
        if start == length:
            result.append(path.copy())
            return
        for end in range(start, length):
            if palindrome[start][end]:
                path.append(text[start : end + 1])
                visit(end + 1)
                path.pop()

    visit(0)
    return result


def combinations(n, count):
    if n < 0 or count < 0:
        raise ValueError("n and count must be nonnegative")
    result, path = [], []

    def visit(start):
        need = count - len(path)
        if need == 0:
            result.append(tuple(path))
            return
        for value in range(start, n - need + 2):
            path.append(value)
            visit(value + 1)
            path.pop()

    visit(1)
    return result


def combination_sum_three(count, target):
    if count < 0:
        raise ValueError("count must be nonnegative")
    result, path = [], []

    def visit(start, remaining):
        need = count - len(path)
        if need == 0:
            if remaining == 0:
                result.append(tuple(path))
            return
        if 10 - start < need:
            return
        minimum = need * (2 * start + need - 1) // 2
        maximum = need * (19 - need) // 2
        if remaining < minimum or remaining > maximum:
            return
        for value in range(start, 11 - need):
            path.append(value)
            visit(value + 1, remaining - value)
            path.pop()

    visit(1, target)
    return result


def permutations(values):
    """Distinct inputs; permutations distinguish positions otherwise."""
    if len(set(values)) != len(values):
        raise ValueError("values must be distinct")
    result, path = [], []

    def visit(available):
        if available == 0:
            result.append(tuple(path))
            return
        choices = available
        while choices:
            bit = choices & -choices
            choices ^= bit
            path.append(values[bit.bit_length() - 1])
            visit(available ^ bit)
            path.pop()

    visit((1 << len(values)) - 1)
    return result


def n_queens(size):
    """Return tuples of column positions, one per row; size=0 has one empty solution."""
    if size < 0:
        raise ValueError("size must be nonnegative")
    result, path = [], []
    columns, falling, rising = set(), set(), set()

    def visit(row):
        if row == size:
            result.append(tuple(path))
            return
        for column in range(size):
            if column in columns or row - column in falling or row + column in rising:
                continue
            columns.add(column)
            falling.add(row - column)
            rising.add(row + column)
            path.append(column)
            visit(row + 1)
            path.pop()
            columns.remove(column)
            falling.remove(row - column)
            rising.remove(row + column)

    visit(0)
    return result
