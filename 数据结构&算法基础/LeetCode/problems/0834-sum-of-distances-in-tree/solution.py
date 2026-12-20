class Solution:
    def sumOfDistancesInTree(self, n, edges):
        adj = [[] for _ in range(n)]
        for a, b in edges:
            adj[a].append(b)
            adj[b].append(a)
        order = [0]
        parent = [-1] * n
        for u in order:
            for v in adj[u]:
                if v != parent[u]:
                    parent[v] = u
                    order.append(v)
        size = [1] * n
        ans = [0] * n
        for i in range(n - 1, 0, -1):
            v = order[i]
            size[parent[v]] += size[v]
            ans[0] += size[v]
        for i in range(1, n):
            v = order[i]
            ans[v] = ans[parent[v]] + n - 2 * size[v]
        return ans
