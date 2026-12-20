from heapq import heappop, heappush


class Solution:
    def reachableNodes(self, edges, maxMoves, n):
        adj = [[] for _ in range(n)]
        for a, b, count in edges:
            adj[a].append((b, count + 1))
            adj[b].append((a, count + 1))
        dist = [maxMoves + 1] * n
        dist[0] = 0
        q = [(0, 0)]
        while q:
            d, u = heappop(q)
            if d != dist[u]:
                continue
            for v, w in adj[u]:
                if d + w < dist[v]:
                    dist[v] = d + w
                    heappush(q, (d + w, v))
        left = [max(0, maxMoves - d) for d in dist]
        answer = sum(d <= maxMoves for d in dist)
        for u, v, c in edges:
            answer += min(c, left[u] + left[v])
        return answer
