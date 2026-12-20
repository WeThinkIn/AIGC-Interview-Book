class Solution:
    def reachableNodes(self, n, edges, restricted):
        blocked = bytearray(n)
        for x in restricted:
            blocked[x] = 1
        adj = [[] for _ in range(n)]
        for a, b in edges:
            if not blocked[a] and not blocked[b]:
                adj[a].append(b)
                adj[b].append(a)
        q = [0]
        blocked[0] = 1
        for u in q:
            for v in adj[u]:
                if not blocked[v]:
                    blocked[v] = 1
                    q.append(v)
        return len(q)
