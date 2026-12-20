from heapq import heappush, heapreplace


class Solution:
    def maxStarSum(self, vals, edges, k):
        if k == 0:
            return max(vals)
        tops = [[] for _ in vals]
        for a, b in edges:
            for i, x in ((a, vals[b]), (b, vals[a])):
                if x <= 0:
                    continue
                heap = tops[i]
                if len(heap) < k:
                    heappush(heap, x)
                elif x > heap[0]:
                    heapreplace(heap, x)
        return max(x + sum(q) for x, q in zip(vals, tops))
