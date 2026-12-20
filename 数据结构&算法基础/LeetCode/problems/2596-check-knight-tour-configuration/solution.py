class Solution:
    def checkValidGrid(self, grid):
        if grid[0][0] != 0:
            return False
        pos = [None] * (len(grid) ** 2)
        for i, row in enumerate(grid):
            for j, x in enumerate(row):
                pos[x] = (i, j)
        a = b = 0
        for i, j in pos:
            if (i or j) and (i - a) ** 2 + (j - b) ** 2 != 5:
                return False
            a, b = i, j
        return True
