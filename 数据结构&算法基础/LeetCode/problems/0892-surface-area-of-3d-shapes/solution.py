class Solution:
    def surfaceArea(self, grid):
        area = 0
        for i, row in enumerate(grid):
            for j, h in enumerate(row):
                if not h:
                    continue
                area += 4 * h + 2
                if i:
                    area -= 2 * min(h, grid[i - 1][j])
                if j:
                    area -= 2 * min(h, row[j - 1])
        return area
