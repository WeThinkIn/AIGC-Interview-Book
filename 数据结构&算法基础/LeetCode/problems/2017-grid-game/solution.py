class Solution:
    def gridGame(self, grid):
        top = sum(grid[0])
        bottom = 0
        ans = top
        for x, y in zip(*grid):
            top -= x
            ans = min(ans, max(top, bottom))
            bottom += y
        return ans
