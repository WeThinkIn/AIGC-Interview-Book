class Solution:
    def maxIncreaseKeepingSkyline(self, grid):
        top = list(map(max, zip(*grid)))
        return sum(
            min(high, y) - x
            for row in grid
            for high in (max(row),)
            for x, y in zip(row, top)
        )
