class Solution:
    def findBall(self, grid):
        n = len(grid[0])
        dest = list(range(n))
        for row in reversed(grid):
            dest = [
                dest[i + x] if 0 <= i + x < n and row[i + x] == x else -1
                for i, x in enumerate(row)
            ]
        return dest
