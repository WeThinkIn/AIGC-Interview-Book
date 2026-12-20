from collections import deque


class Solution:
    def largestPathValue(self, colors, edges):
        n = len(colors)
        deg = [0] * n
        adj = [[] for _ in range(n)]
        for u, v in edges:
            adj[u].append(v)
            deg[v] += 1
        dp = [[0] * 26 for _ in range(n)]
        q = deque(i for i, d in enumerate(deg) if not d)
        seen = ans = 0
        while q:
            u = q.popleft()
            seen += 1
            code = ord(colors[u]) - 97
            row = dp[u]
            row[code] += 1
            ans = max(ans, row[code])
            for v in adj[u]:
                dest = dp[v]
                for j, c in enumerate(row):
                    if c > dest[j]:
                        dest[j] = c
                deg[v] -= 1
                if not deg[v]:
                    q.append(v)
        return ans if seen == n else -1
