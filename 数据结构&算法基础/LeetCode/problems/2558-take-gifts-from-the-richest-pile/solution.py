from heapq import heapify, heapreplace
from math import isqrt


class Solution:
    def pickGifts(self, gifts, k):
        q = [-v for v in gifts]
        heapify(q)
        for _ in range(k):
            if q[0] == -1:
                break
            heapreplace(q, -isqrt(-q[0]))
        return -sum(q)
