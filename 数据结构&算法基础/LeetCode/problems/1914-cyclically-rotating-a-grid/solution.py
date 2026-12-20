class Solution:
    def rotateGrid(self, grid, k):
        m, n = len(grid), len(grid[0])
        for t in range(min(m, n) // 2):
            b, r = m - 1 - t, n - 1 - t
            edge = [(i, t) for i in range(t, b)]
            edge += [(b, j) for j in range(t, r)]
            edge += [(i, r) for i in range(b, t, -1)]
            edge += [(t, j) for j in range(r, t, -1)]
            vals = [grid[i][j] for i, j in edge]
            for q, (i, j) in enumerate(edge):
                grid[i][j] = vals[(q - k) % len(edge)]
        return grid
