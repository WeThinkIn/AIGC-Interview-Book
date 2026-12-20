class Solution:
    def countNegatives(self, grid):
        j = len(grid[0])
        ans = 0
        for row in grid:
            while j and row[j - 1] < 0:
                j -= 1
            ans += len(row) - j
        return ans
