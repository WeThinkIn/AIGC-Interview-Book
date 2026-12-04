"""Search and local sequence invariants; contracts are explicit per function."""

from __future__ import annotations


def sorted_two_sum(values, target):
    """Return zero-based distinct indices or None; values must be nondecreasing."""
    left, right = 0, len(values) - 1
    while left < right:
        total = values[left] + values[right]
        if total == target:
            return left, right
        if total < target:
            left += 1
        else:
            right -= 1
    return None


def lower_bound_closed(values, target):
    left, right = 0, len(values) - 1
    while left <= right:
        middle = left + (right - left) // 2
        if values[middle] >= target:
            right = middle - 1
        else:
            left = middle + 1
    return left


def lower_bound_open(values, target):
    left, right = -1, len(values)
    while left + 1 < right:
        middle = left + (right - left) // 2
        if values[middle] >= target:
            right = middle
        else:
            left = middle
    return right


def lower_bound_half_open(values, target):
    left, right = 0, len(values)
    while left < right:
        middle = left + (right - left) // 2
        if values[middle] >= target:
            right = middle
        else:
            left = middle + 1
    return left


def longest_bounded_sum(values, limit):
    """Return longest contiguous length; nonnegative values and limit required."""
    if limit < 0 or any(value < 0 for value in values):
        raise ValueError("nonnegative values and limit required")
    left = total = best = 0
    for right, value in enumerate(values):
        total += value
        while total > limit:
            total -= values[left]
            left += 1
        best = max(best, right - left + 1)
    return best


def valid_brackets(text):
    matching = {"(": ")", "[": "]", "{": "}"}
    stack = []
    for character in text:
        if character not in "()[]{}":
            raise ValueError("only bracket characters are accepted")
        if character in matching:
            stack.append(character)
        elif not stack or matching[stack.pop()] != character:
            return False
    return not stack


def longest_valid_parentheses(text):
    if any(character not in "()" for character in text):
        raise ValueError("only round parentheses are accepted")
    stack, best = [-1], 0
    for index, character in enumerate(text):
        if character == "(":
            stack.append(index)
        else:
            stack.pop()
            if stack:
                best = max(best, index - stack[-1])
            else:
                stack.append(index)
    return best


def insertion_sort(values, key=lambda value: value):
    """Stable in-place insertion sort; key must be deterministic and ordered."""
    for index in range(1, len(values)):
        item, position = values[index], index - 1
        item_key = key(item)
        while position >= 0 and key(values[position]) > item_key:
            values[position + 1] = values[position]
            position -= 1
        values[position + 1] = item
    return values
