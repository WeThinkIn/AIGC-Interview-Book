class Solution:
    def projectionArea(self, grid):
        return (
            sum(x > 0 for row in grid for x in row)
            + sum(map(max, grid))
            + sum(map(max, zip(*grid)))
        )
