from collections import Counter
from itertools import groupby


class Solution:
    def maxRepOpt1(self, text):
        freq = Counter(text)
        runs = groupby(text)
        last = None
        prev = None
        best = 0
        for ch, it in runs:
            size = sum(1 for _ in it)
            total = size
            if prev and prev[1] == 1 and last and last[0] == ch:
                total += last[1]
            best = max(best, min(freq[ch], total + 1))
            last, prev = prev, (ch, size)
        return best
