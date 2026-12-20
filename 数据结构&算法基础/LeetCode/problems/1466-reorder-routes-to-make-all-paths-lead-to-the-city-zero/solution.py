class Solution:
    def minReorder(self, n, connections):
        g = [[] for _ in range(n)]
        for a, b in connections:
            g[a].append((b, 1))
            g[b].append((a, 0))
        ans = 0
        stack = [(0, -1)]
        while stack:
            i, p = stack.pop()
            for j, wrong in g[i]:
                if j != p:
                    ans += wrong
                    stack.append((j, i))
        return ans
