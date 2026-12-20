from collections import deque


class Solution:
    def minCost(self, grid):
        m, n = len(grid), len(grid[0])
        dist = [[m * n] * n for _ in range(m)]
        dist[0][0] = 0
        q = deque([(0, 0, 0)])
        while q:
            cost, i, j = q.popleft()
            if cost != dist[i][j]:
                continue
            if i == m - 1 and j == n - 1:
                return cost
            for d, (u, v) in enumerate(
                ((i, j + 1), (i, j - 1), (i + 1, j), (i - 1, j)), 1
            ):
                if 0 <= u < m and 0 <= v < n:
                    price = int(grid[i][j] != d)
                    if cost + price < dist[u][v]:
                        dist[u][v] = cost + price
                        if price:
                            q.append((cost + 1, u, v))
                        else:
                            q.appendleft((cost, u, v))
