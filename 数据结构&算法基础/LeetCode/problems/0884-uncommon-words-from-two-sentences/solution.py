from collections import Counter


class Solution:
    def uncommonFromSentences(self, s1, s2):
        freq = Counter(s1.split())
        freq.update(s2.split())
        return [s for s, c in freq.items() if c == 1]
