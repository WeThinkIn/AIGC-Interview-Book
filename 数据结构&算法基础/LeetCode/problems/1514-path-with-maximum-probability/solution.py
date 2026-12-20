from heapq import heappop, heappush


class Solution:
    def maxProbability(self, n, edges, succProb, start_node, end_node):
        g = [[] for _ in range(n)]
        for (a, b), p in zip(edges, succProb):
            g[a].append((b, p))
            g[b].append((a, p))
        best = [0.0] * n
        best[start_node] = 1.0
        q = [(-1.0, start_node)]
        while q:
            val, u = heappop(q)
            chance = -val
            if chance < best[u]:
                continue
            if u == end_node:
                return chance
            for v, p in g[u]:
                new = chance * p
                if new > best[v]:
                    best[v] = new
                    heappush(q, (-new, v))
        return 0.0
