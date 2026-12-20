class Solution:
    def shiftGrid(self, grid, k):
        m, n = len(grid), len(grid[0])
        ans = [[0] * n for _ in range(m)]
        k %= m * n
        for i, row in enumerate(grid):
            for j, x in enumerate(row):
                p = (i * n + j + k) % (m * n)
                ans[p // n][p % n] = x
        return ans
