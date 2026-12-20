from collections import Counter


class Solution:
    def equalPairs(self, grid):
        rows = Counter(map(tuple, grid))
        return sum(rows[column] for column in zip(*grid))
