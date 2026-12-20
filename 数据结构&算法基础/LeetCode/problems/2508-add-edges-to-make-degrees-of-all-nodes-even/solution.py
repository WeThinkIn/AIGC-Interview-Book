class Solution:
    def isPossible(self, n, edges):
        adj = [set() for _ in range(n + 1)]
        for x, y in edges:
            adj[x].add(y)
            adj[y].add(x)
        odd = [i for i in range(1, n + 1) if len(adj[i]) % 2]
        if not odd:
            return True
        if len(odd) == 2:
            a, b = odd
            if b not in adj[a]:
                return True
            return any(i not in adj[a] and i not in adj[b] for i in range(1, n + 1))
        if len(odd) == 4:
            a, b, c, d = odd
            return any(
                x not in adj[a] and z not in adj[y]
                for x, y, z in ((b, c, d), (c, b, d), (d, b, c))
            )
        return False
