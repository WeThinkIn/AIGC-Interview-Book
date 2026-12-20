class Solution:
    def minFallingPathSum(self, grid):
        prev = grid[0]
        for r in range(1, len(grid)):
            low = second = float("inf")
            for j, x in enumerate(prev):
                if x < low:
                    second, low, pos = low, x, j
                elif x < second:
                    second = x
            prev = [x + (second if j == pos else low) for j, x in enumerate(grid[r])]
        return min(prev)
