class Solution:
    def maxSum(self, grid):
        best = 0
        for i in range(1, len(grid) - 1):
            a, b, c = grid[i - 1], grid[i], grid[i + 1]
            for j in range(1, len(b) - 1):
                value = a[j - 1] + a[j] + a[j + 1] + b[j] + c[j - 1] + c[j] + c[j + 1]
                if value > best:
                    best = value
        return best
