from collections import Counter


class Solution:
    def similarPairs(self, words):
        freq = Counter(map(frozenset, words))
        return sum(c * (c - 1) // 2 for c in freq.values())
