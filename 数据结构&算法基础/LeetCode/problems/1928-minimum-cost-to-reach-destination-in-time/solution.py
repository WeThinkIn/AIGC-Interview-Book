from heapq import heappush, heappop


class Solution:
    def minCost(self, maxTime, edges, passingFees):
        n = len(passingFees)
        adj = [[] for _ in range(n)]
        for x, y, t in edges:
            adj[x].append((y, t))
            adj[y].append((x, t))
        heap = [(passingFees[0], 0, 0)]
        fastest = [maxTime + 1] * n
        while heap:
            cost, time, u = heappop(heap)
            if time >= fastest[u]:
                continue
            if u == n - 1:
                return cost
            fastest[u] = time
            for v, t in adj[u]:
                if time + t < fastest[v]:
                    heappush(heap, (cost + passingFees[v], time + t, v))
        return -1
