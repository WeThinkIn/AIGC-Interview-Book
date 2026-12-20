class Solution:
    def closedIsland(self, grid):
        m, n = len(grid), len(grid[0])
        ans = 0
        for i in range(m):
            for j in range(n):
                if grid[i][j]:
                    continue
                grid[i][j] = 1
                q = [(i, j)]
                closed = True
                for x, y in q:
                    if x in (0, m - 1) or y in (0, n - 1):
                        closed = False
                    for a, b in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                        if 0 <= a < m and 0 <= b < n and not grid[a][b]:
                            grid[a][b] = 1
                            q.append((a, b))
                ans += closed
        return ans
