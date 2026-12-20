from heapq import heappush, heappop


class Solution:
    def networkDelayTime(self, times, n, k):
        adj = [[] for _ in range(n + 1)]
        for a, b, t in times:
            adj[a].append((b, t))
        dist = [float("inf")] * (n + 1)
        dist[k] = 0
        pending = [(0, k)]
        remaining = n
        while pending:
            t, u = heappop(pending)
            if t != dist[u]:
                continue
            remaining -= 1
            if not remaining:
                return t
            for v, c in adj[u]:
                arrival = t + c
                if arrival < dist[v]:
                    dist[v] = arrival
                    heappush(pending, (arrival, v))
        return -1
