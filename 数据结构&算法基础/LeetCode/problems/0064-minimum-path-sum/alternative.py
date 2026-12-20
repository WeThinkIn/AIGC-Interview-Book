class Solution:
    def minPathSum(self, grid):
        prev = grid[0]
        for i in range(1, len(prev)):
            prev[i] += prev[i - 1]
        for j in range(1, len(grid)):
            row = grid[j]
            row[0] += prev[0]
            for i in range(1, len(row)):
                up = prev[i]
                left = row[i - 1]
                row[i] += up if up < left else left
            prev = row
        return prev[-1]
