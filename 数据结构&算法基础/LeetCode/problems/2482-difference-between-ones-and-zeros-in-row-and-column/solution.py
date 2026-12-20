class Solution:
    def onesMinusZeros(self, grid):
        m, n = len(grid), len(grid[0])
        cols = [2 * sum(col) - m for col in zip(*grid)]
        out = []
        for row in grid:
            d = 2 * sum(row) - n
            out.append([d + x for x in cols])
        return out
