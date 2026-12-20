class Solution:
    def frogPosition(self, n, edges, t, target):
        g = [[] for _ in range(n + 1)]
        for a, b in edges:
            g[a].append(b)
            g[b].append(a)
        stack = [(1, 0, t, 1)]
        while stack:
            x, p, left, den = stack.pop()
            degree = len(g[x]) - int(p != 0)
            if x == target:
                return 1 / den if left == 0 or not degree else 0.0
            if left and degree:
                for y in g[x]:
                    if y != p:
                        stack.append((y, x, left - 1, den * degree))
        return 0.0
