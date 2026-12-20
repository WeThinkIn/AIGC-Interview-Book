class Solution:
    def validTree(self, n, edges):
        if len(edges) != n - 1:
            return False
        g = [[] for _ in range(n)]
        for u, v in edges:
            g[u].append(v)
            g[v].append(u)
        seen = {0}
        q = [0]
        for u in q:
            for v in g[u]:
                if v not in seen:
                    seen.add(v)
                    q.append(v)
        return len(q) == n
