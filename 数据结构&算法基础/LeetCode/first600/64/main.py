class Solution:
    def minPathSum(self, grid):
        for i, row in enumerate(grid):
            for j in range(len(row)):
                if i and j:
                    row[j] += min(grid[i - 1][j], row[j - 1])
                elif i:
                    row[j] += grid[i - 1][j]
                elif j:
                    row[j] += row[j - 1]
        return grid[-1][-1]
