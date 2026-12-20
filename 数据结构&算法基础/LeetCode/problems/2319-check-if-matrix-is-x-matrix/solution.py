class Solution:
    def checkXMatrix(self, grid):
        n = len(grid)
        return all(
            bool(x) == (i == j or i + j == n - 1)
            for i, row in enumerate(grid)
            for j, x in enumerate(row)
        )
