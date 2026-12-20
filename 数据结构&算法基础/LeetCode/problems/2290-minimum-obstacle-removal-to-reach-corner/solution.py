from collections import deque


class Solution:
    def minimumObstacles(self, grid):
        m, n = len(grid), len(grid[0])
        q = deque([(0, 0, 0)])
        seen = [bytearray(n) for _ in range(m)]
        seen[0][0] = 1
        while q:
            i, j, cost = q.popleft()
            if i == m - 1 and j == n - 1:
                return cost
            for x, y in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if 0 <= x < m and 0 <= y < n and not seen[x][y]:
                    seen[x][y] = 1
                    if grid[x][y]:
                        q.append((x, y, cost + 1))
                    else:
                        q.appendleft((x, y, cost))
