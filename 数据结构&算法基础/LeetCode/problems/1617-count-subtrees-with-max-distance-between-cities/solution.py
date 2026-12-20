class Solution:
    def countSubgraphsForEachDiameter(self, n, edges):
        g = [[] for _ in range(n)]
        for a, b in edges:
            g[a - 1].append(b - 1)
            g[b - 1].append(a - 1)
        answer = [0] * (n - 1)

        def visit(x, p):
            states = {(0, 0): 1}
            for y in g[x]:
                if y == p:
                    continue
                child = visit(y, x)
                merged = states.copy()
                for (h, d), cnt in states.items():
                    for (h2, d2), count in child.items():
                        key = (max(h, h2 + 1), max(d, d2, h + h2 + 1))
                        merged[key] = merged.get(key, 0) + cnt * count
                states = merged
            for (h, d), count in states.items():
                if d:
                    answer[d - 1] += count
            return states

        visit(0, -1)
        return answer
