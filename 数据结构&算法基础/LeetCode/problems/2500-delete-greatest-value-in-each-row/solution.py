class Solution:
    def deleteGreatestValue(self, grid):
        for row in grid:
            row.sort()
        return sum(map(max, zip(*grid)))
