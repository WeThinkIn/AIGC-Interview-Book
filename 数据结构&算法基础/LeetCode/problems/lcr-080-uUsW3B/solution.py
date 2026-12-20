from itertools import combinations


class Solution:
    def combine(self, n: int, k: int) -> list[list[int]]:
        return [list(item) for item in combinations(range(1, n + 1), k)]
