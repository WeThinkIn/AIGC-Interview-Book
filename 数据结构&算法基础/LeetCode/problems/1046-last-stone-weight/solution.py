from heapq import heapify, heappop, heappush


class Solution:
    def lastStoneWeight(self, stones):
        q = [-x for x in stones]
        heapify(q)
        while len(q) > 1:
            a = heappop(q)
            b = heappop(q)
            if a != b:
                heappush(q, a - b)
        return -q[0] if q else 0
