class Solution:
    def shortestAlternatingPaths(self, n, redEdges, blueEdges):
        adj = [[[] for _ in range(n)] for _ in range(2)]
        for c, edges in enumerate((redEdges, blueEdges)):
            for a, b in edges:
                adj[c][a].append(b)
        dist = [[-1] * n for _ in range(2)]
        dist[0][0] = dist[1][0] = 0
        q = [(0, 0), (0, 1)]
        for u, c in q:
            for v in adj[c][u]:
                if dist[1 - c][v] < 0:
                    dist[1 - c][v] = dist[c][u] + 1
                    q.append((v, 1 - c))
        return [max(a, b) if min(a, b) < 0 else min(a, b) for a, b in zip(*dist)]
