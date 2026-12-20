class Solution:
    def maxOutput(self, n, edges, price):
        g = [[] for _ in range(n)]
        for x, y in edges:
            g[x].append(y)
            g[y].append(x)
        parent = [-1] * n
        order = [0]
        for x in order:
            for y in g[x]:
                if y != parent[x]:
                    parent[y] = x
                    order.append(y)
        full = price[:]
        cut = [0] * n
        ans = 0
        for x in reversed(order[1:]):
            p = parent[x]
            ans = max(ans, full[p] + cut[x], cut[p] + full[x])
            full[p] = max(full[p], price[p] + full[x])
            cut[p] = max(cut[p], price[p] + cut[x])
        return ans
