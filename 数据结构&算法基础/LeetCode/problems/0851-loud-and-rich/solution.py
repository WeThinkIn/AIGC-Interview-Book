class Solution:
    def loudAndRich(self, richer, quiet):
        n = len(quiet)
        edges = [[] for _ in quiet]
        degree = [0] * n
        for u, v in richer:
            edges[u].append(v)
            degree[v] += 1
        ans = list(range(n))
        order = [u for u in range(n) if degree[u] == 0]
        for u in order:
            for v in edges[u]:
                if quiet[ans[u]] < quiet[ans[v]]:
                    ans[v] = ans[u]
                degree[v] -= 1
                if degree[v] == 0:
                    order.append(v)
        return ans
