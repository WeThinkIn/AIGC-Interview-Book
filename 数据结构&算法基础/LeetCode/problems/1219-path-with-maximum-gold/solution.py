class Solution:
    def getMaximumGold(self, grid):
        m, n = len(grid), len(grid[0])

        def dig(i, j):
            v = grid[i][j]
            grid[i][j] = 0
            best = 0
            for x, y in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                if 0 <= x < m and 0 <= y < n and grid[x][y]:
                    best = max(best, dig(x, y))
            grid[i][j] = v
            return best + v

        return max(
            (dig(i, j) for i in range(m) for j in range(n) if grid[i][j]), default=0
        )
