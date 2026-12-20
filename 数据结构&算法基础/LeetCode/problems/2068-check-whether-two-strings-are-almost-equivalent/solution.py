from collections import Counter


class Solution:
    def checkAlmostEquivalent(self, word1, word2):
        d = Counter(word1)
        d.subtract(word2)
        return all(-3 <= v <= 3 for v in d.values())
