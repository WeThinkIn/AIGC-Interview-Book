class Solution:
    def minScore(self, n, roads):
        adj = [[] for _ in range(n + 1)]
        for a, b, w in roads:
            adj[a].append((b, w))
            adj[b].append((a, w))
        seen = bytearray(n + 1)
        seen[1] = 1
        q = [1]
        best = float("inf")
        for x in q:
            for y, d in adj[x]:
                if d < best:
                    best = d
                if not seen[y]:
                    seen[y] = 1
                    q.append(y)
        return best
