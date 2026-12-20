class Solution:
    def getAncestors(self, n, edges):
        adj = [[] for _ in range(n)]
        deg = [0] * n
        for u, v in edges:
            adj[u].append(v)
            deg[v] += 1
        q = [i for i, d in enumerate(deg) if not d]
        masks = [0] * n
        for u in q:
            incoming = masks[u] | (1 << u)
            for v in adj[u]:
                masks[v] |= incoming
                deg[v] -= 1
                if not deg[v]:
                    q.append(v)
        return [[i for i, b in enumerate(bin(x)[2:][::-1]) if b == "1"] for x in masks]
