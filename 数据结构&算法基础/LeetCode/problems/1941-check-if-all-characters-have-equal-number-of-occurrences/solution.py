from collections import Counter


class Solution:
    def areOccurrencesEqual(self, s):
        return len(set(Counter(s).values())) == 1
