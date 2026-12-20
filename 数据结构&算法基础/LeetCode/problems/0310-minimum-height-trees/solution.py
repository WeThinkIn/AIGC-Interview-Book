class Solution:
    def findMinHeightTrees(self, n, edges):
        if n <= 2:
            return list(range(n))
        adj = [[] for _ in range(n)]
        degree = [0] * n
        for a, b in edges:
            adj[a].append(b)
            adj[b].append(a)
            degree[a] += 1
            degree[b] += 1
        leaves = [i for i, d in enumerate(degree) if d == 1]
        while n > 2:
            n -= len(leaves)
            nxt = []
            for leaf in leaves:
                for v in adj[leaf]:
                    degree[v] -= 1
                    if degree[v] == 1:
                        nxt.append(v)
            leaves = nxt
        return leaves
