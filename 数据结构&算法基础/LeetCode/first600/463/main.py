class Solution:
    def islandPerimeter(self, grid):
        perimeter = 0
        for i, row in enumerate(grid):
            for j, x in enumerate(row):
                if x:
                    perimeter += 4
                    if i and grid[i - 1][j]:
                        perimeter -= 2
                    if j and row[j - 1]:
                        perimeter -= 2
        return perimeter
