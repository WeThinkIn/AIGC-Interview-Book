class Solution:
    def minPathCost(self, grid, moveCost):
        dp = grid[-1][:]
        for i in range(len(grid) - 2, -1, -1):
            dp = [x + min(c + y for c, y in zip(moveCost[x], dp)) for x in grid[i]]
        return min(dp)
