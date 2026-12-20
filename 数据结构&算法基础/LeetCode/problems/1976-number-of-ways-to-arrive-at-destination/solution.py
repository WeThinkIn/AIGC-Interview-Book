from heapq import heappop, heappush


class Solution:
    def countPaths(self, n, roads):
        adj = [[] for _ in range(n)]
        for x, y, w in roads:
            adj[x].append((y, w))
            adj[y].append((x, w))
        dist = [float("inf")] * n
        dist[0] = 0
        count = [0] * n
        count[0] = 1
        heap = [(0, 0)]
        while heap:
            d, u = heappop(heap)
            if d != dist[u]:
                continue
            if u == n - 1:
                return count[u]
            for v, w in adj[u]:
                nd = d + w
                if nd < dist[v]:
                    dist[v] = nd
                    count[v] = count[u]
                    heappush(heap, (nd, v))
                elif nd == dist[v]:
                    count[v] = (count[v] + count[u]) % 1000000007
