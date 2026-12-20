from collections import Counter
from heapq import nsmallest


class Solution:
    def topKFrequent(self, words, k):
        count = Counter(words)
        return nsmallest(k, count, key=lambda w: (-count[w], w))
