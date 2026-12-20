from collections import Counter


class Solution:
    def makeEqual(self, words):
        n = len(words)
        freq = Counter(c for w in words for c in w)
        return all(v % n == 0 for v in freq.values())
