class Solution:
    def gardenNoAdj(self, n, paths):
        adj = [[] for _ in range(n)]
        for a, b in paths:
            adj[a - 1].append(b - 1)
            adj[b - 1].append(a - 1)
        colors = [0] * n
        for i, others in enumerate(adj):
            used = {colors[j] for j in others}
            colors[i] = next(x for x in (1, 2, 3, 4) if x not in used)
        return colors
