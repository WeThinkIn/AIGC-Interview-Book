class Solution:
    def minTrioDegree(self, n, edges):
        deg = [0] * (n + 1)
        for x, y in edges:
            deg[x] += 1
            deg[y] += 1
        order = sorted(range(1, n + 1), key=deg.__getitem__)
        bit = [0] * (n + 1)
        for i, u in enumerate(order):
            bit[u] = 1 << i
        adj = [0] * (n + 1)
        for u, v in edges:
            adj[u] |= bit[v]
            adj[v] |= bit[u]
        best = 3 * n
        for u, v in edges:
            common = adj[u] & adj[v]
            if common:
                w = order[(common & -common).bit_length() - 1]
                best = min(best, deg[u] + deg[v] + deg[w] - 6)
                if not best:
                    return 0
        return best if best < 3 * n else -1
