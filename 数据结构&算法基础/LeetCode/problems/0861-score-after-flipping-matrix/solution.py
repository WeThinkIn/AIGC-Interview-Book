class Solution:
    def matrixScore(self, grid):
        m, n = len(grid), len(grid[0])
        ans = m << (n - 1)
        for j in range(1, n):
            ones = sum(row[j] == row[0] for row in grid)
            ans += max(ones, m - ones) << (n - 1 - j)
        return ans
