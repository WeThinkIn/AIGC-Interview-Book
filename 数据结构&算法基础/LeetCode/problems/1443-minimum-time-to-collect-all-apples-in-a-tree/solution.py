class Solution:
    def minTime(self, n, edges, hasApple):
        adj = [[] for _ in range(n)]
        for x, y in edges:
            adj[x].append(y)
            adj[y].append(x)
        order = [0]
        parent = [-1] * n
        for x in order:
            for y in adj[x]:
                if y != parent[x]:
                    parent[y] = x
                    order.append(y)
        keep = hasApple.copy()
        cost = 0
        for x in reversed(order):
            if x and keep[x]:
                keep[parent[x]] = True
                cost += 2
        return cost
