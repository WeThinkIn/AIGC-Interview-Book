from heapq import heappop, heappush
from math import inf


class Solution:
    def minimumWeight(self, n, edges, src1, src2, dest):
        adj = [[] for _ in range(n)]
        rev = [[] for _ in range(n)]
        for x, y, w in edges:
            adj[x].append((y, w))
            rev[y].append((x, w))

        def distances(graph, start):
            d = [inf] * n
            d[start] = 0
            q = [(0, start)]
            while q:
                cost, u = heappop(q)
                if cost != d[u]:
                    continue
                for v, w in graph[u]:
                    alt = cost + w
                    if alt < d[v]:
                        d[v] = alt
                        heappush(q, (alt, v))
            return d

        a = distances(adj, src1)
        if a[dest] == inf:
            return -1
        b = distances(adj, src2)
        if b[dest] == inf:
            return -1
        c = distances(rev, dest)
        return min(x + y + z for x, y, z in zip(a, b, c))
