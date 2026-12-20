from heapq import heappop, heappush


class Solution:
    def minimumEffortPath(self, heights):
        m, n = len(heights), len(heights[0])
        cost = [[float("inf")] * n for _ in range(m)]
        cost[0][0] = 0
        q = [(0, 0, 0)]
        while q:
            c, i, j = heappop(q)
            if c != cost[i][j]:
                continue
            if i == m - 1 and j == n - 1:
                return c
            h = heights[i][j]
            for u, v in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if 0 <= u < m and 0 <= v < n:
                    val = max(c, abs(h - heights[u][v]))
                    if val < cost[u][v]:
                        cost[u][v] = val
                        heappush(q, (val, u, v))
