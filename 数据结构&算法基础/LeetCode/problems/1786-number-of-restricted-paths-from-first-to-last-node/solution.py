from heapq import heappop, heappush


class Solution:
    def countRestrictedPaths(self, n, edges):
        adj = [[] for _ in range(n + 1)]
        for u, v, w in edges:
            adj[u].append((v, w))
            adj[v].append((u, w))
        dist = [float("inf")] * (n + 1)
        ways = [0] * (n + 1)
        dist[n] = 0
        ways[n] = 1
        heap = [(0, n)]
        while heap:
            d, u = heappop(heap)
            if d != dist[u]:
                continue
            total = ways[u]
            for v, w in adj[u]:
                if dist[v] < d:
                    total += ways[v]
                elif d + w < dist[v]:
                    dist[v] = d + w
                    heappush(heap, (d + w, v))
            ways[u] = total % 1000000007
            if u == 1:
                return ways[u]
