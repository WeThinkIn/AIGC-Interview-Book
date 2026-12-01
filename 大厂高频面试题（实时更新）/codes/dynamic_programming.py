"""Interview DP examples with explicit empty-input and numeric-domain contracts."""

from __future__ import annotations

from bisect import bisect_left


def _nonnegative_integers(values):
    if any(type(value) is not int or value < 0 for value in values):
        raise ValueError("need nonnegative integers")


def edit_distance(first, second):
    if len(first) < len(second):
        first, second = second, first
    row = list(range(len(second) + 1))
    for i, left in enumerate(first, 1):
        diagonal, row[0] = row[0], i
        for j, right in enumerate(second, 1):
            above = row[j]
            row[j] = min(above + 1, row[j - 1] + 1, diagonal + (left != right))
            diagonal = above
    return row[-1]


def _coins(coins, amount):
    _nonnegative_integers([amount, *coins])
    if 0 in coins:
        raise ValueError("coin denominations must be positive")
    return sorted(set(coins))


def minimum_coins(coins, amount):
    coins = _coins(coins, amount)
    unreachable = amount + 1
    dp = [0] + [unreachable] * amount
    for value in range(1, amount + 1):
        for coin in coins:
            if coin > value:
                break
            dp[value] = min(dp[value], dp[value - coin] + 1)
    return -1 if dp[-1] == unreachable else dp[-1]


def coin_combinations(coins, amount):
    coins = _coins(coins, amount)
    dp = [1] + [0] * amount
    for coin in coins:
        for value in range(coin, amount + 1):
            dp[value] += dp[value - coin]
    return dp[-1]


def knapsack(weights, values, capacity, *, unlimited=False):
    """Maximum value at weight <= capacity, with empty selection allowed."""
    _nonnegative_integers([capacity, *weights])
    if len(weights) != len(values) or any(weight == 0 for weight in weights):
        raise ValueError("need equal lengths and positive weights")
    if any(type(value) is not int for value in values):
        raise ValueError("values must be integers")
    dp = [0] * (capacity + 1)
    for weight, value in zip(weights, values):
        positions = (
            range(weight, capacity + 1)
            if unlimited
            else range(capacity, weight - 1, -1)
        )
        for position in positions:
            dp[position] = max(dp[position], dp[position - weight] + value)
    return dp[-1]


def target_sum_ways(values, target):
    _nonnegative_integers(values)
    if type(target) is not int:
        raise ValueError("target must be an integer")
    total = sum(values)
    if abs(target) > total or (total - target) % 2:
        return 0
    negative_sum = (total - target) // 2
    dp = [1] + [0] * negative_sum
    for value in values:
        for position in range(negative_sum, value - 1, -1):
            dp[position] += dp[position - value]
    return dp[-1]


def equal_partition(values):
    _nonnegative_integers(values)
    total = sum(values)
    if total % 2:
        return False
    target = total // 2
    bits, mask = 1, (1 << (target + 1)) - 1
    for value in values:
        if value <= target:
            bits = (bits | (bits << value)) & mask
    return bool((bits >> target) & 1)


def longest_palindrome_substring(text):
    best_start = best_length = 0
    for center in range(len(text)):
        for left, right in ((center, center), (center, center + 1)):
            while left >= 0 and right < len(text) and text[left] == text[right]:
                length = right - left + 1
                if length > best_length or (
                    length == best_length and left < best_start
                ):
                    best_start, best_length = left, length
                left -= 1
                right += 1
    return text[best_start : best_start + best_length]


def longest_palindrome_subsequence(text):
    length = len(text)
    if length == 0:
        return 0
    dp = [[0] * length for _ in range(length)]
    for left in range(length - 1, -1, -1):
        dp[left][left] = 1
        for right in range(left + 1, length):
            dp[left][right] = (
                (2 + dp[left + 1][right - 1])
                if text[left] == text[right]
                else max(dp[left + 1][right], dp[left][right - 1])
            )
    return dp[0][-1]


def lis_length(values):
    tails = []
    for value in values:
        position = bisect_left(tails, value)
        if position == len(tails):
            tails.append(value)
        else:
            tails[position] = value
    return len(tails)


def lcs_length(first, second):
    if len(first) < len(second):
        first, second = second, first
    row = [0] * (len(second) + 1)
    for left in first:
        diagonal = 0
        for index, right in enumerate(second, 1):
            above = row[index]
            row[index] = diagonal + 1 if left == right else max(above, row[index - 1])
            diagonal = above
    return row[-1]


def maximum_subarray(values):
    if not values:
        raise ValueError("a nonempty array is required")
    best = ending = values[0]
    for index in range(1, len(values)):
        value = values[index]
        ending = max(value, ending + value)
        best = max(best, ending)
    return best


def climb_stairs(steps):
    _nonnegative_integers([steps])
    previous, current = 1, 1
    for _ in range(steps):
        previous, current = current, previous + current
    return previous


def grid_paths(rows, columns):
    _nonnegative_integers([rows, columns])
    if rows == 0 or columns == 0:
        raise ValueError("grid dimensions must be positive")
    if rows < columns:
        rows, columns = columns, rows
    dp = [1] * columns
    for _ in range(1, rows):
        for column in range(1, columns):
            dp[column] += dp[column - 1]
    return dp[-1]


def count_digit_one(number):
    _nonnegative_integers([number])
    factor, result = 1, 0
    while factor <= number:
        high, current, low = (
            number // (factor * 10),
            number // factor % 10,
            number % factor,
        )
        result += high * factor
        if current == 1:
            result += low + 1
        elif current > 1:
            result += factor
        factor *= 10
    return result
