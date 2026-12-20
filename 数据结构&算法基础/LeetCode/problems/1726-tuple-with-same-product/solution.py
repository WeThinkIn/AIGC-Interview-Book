from collections import Counter
from itertools import combinations


class Solution:
    def tupleSameProduct(self, nums):
        freq = Counter(x * y for x, y in combinations(nums, 2))
        return sum(c * (c - 1) for c in freq.values()) * 4
