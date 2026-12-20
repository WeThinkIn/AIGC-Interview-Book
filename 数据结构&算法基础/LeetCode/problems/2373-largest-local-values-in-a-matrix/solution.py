class Solution:
    def largestLocal(self, grid):
        n = len(grid)
        out = []
        for i in range(n - 2):
            columns = list(map(max, grid[i], grid[i + 1], grid[i + 2]))
            out.append(
                [max(columns[j], columns[j + 1], columns[j + 2]) for j in range(n - 2)]
            )
        return out
