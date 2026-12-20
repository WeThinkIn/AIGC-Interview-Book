from heapq import heappush, heappop


class Solution:
    def maximalPathQuality(self, values, edges, maxTime):
        adj = [[] for _ in values]
        for u, v, t in edges:
            adj[u].append((v, t))
            adj[v].append((u, t))
        dist = [maxTime + 1] * len(values)
        dist[0] = 0
        q = [(0, 0)]
        while q:
            d, u = heappop(q)
            if d != dist[u]:
                continue
            for v, t in adj[u]:
                if d + t < dist[v]:
                    dist[v] = d + t
                    heappush(q, (d + t, v))
        seen = bytearray(len(values))
        seen[0] = 1
        best = values[0]

        def walk(u, left, total):
            nonlocal best
            if u == 0 and total > best:
                best = total
            for v, t in adj[u]:
                if t + dist[v] <= left:
                    extra = 0 if seen[v] else values[v]
                    seen[v] += 1
                    walk(v, left - t, total + extra)
                    seen[v] -= 1

        walk(0, maxTime, values[0])
        return best
