from heapq import heappush, heapreplace


class Solution:
    def maximumScore(self, scores, edges):
        top = [[] for _ in scores]
        for u, v in edges:
            for x, y in ((u, v), (v, u)):
                heap = top[x]
                if len(heap) < 3:
                    heappush(heap, (scores[y], y))
                elif scores[y] > heap[0][0]:
                    heapreplace(heap, (scores[y], y))
        best = -1
        for u, v in edges:
            base = scores[u] + scores[v]
            for x, a in top[u]:
                if a == v:
                    continue
                for y, b in top[v]:
                    if b != u and b != a:
                        best = max(best, base + x + y)
        return best
