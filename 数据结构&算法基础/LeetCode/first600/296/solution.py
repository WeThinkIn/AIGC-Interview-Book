class Solution:
    def minTotalDistance(self, grid):
        rows = []
        cols = []
        for i, row in enumerate(grid):
            rows.extend([i] * sum(row))
        for j, col in enumerate(zip(*grid)):
            cols.extend([j] * sum(col))

        def cost(a):
            return sum(a[-i - 1] - a[i] for i in range(len(a) // 2))

        return cost(rows) + cost(cols)
