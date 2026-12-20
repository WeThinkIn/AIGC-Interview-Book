from math import comb


class Solution:
    def createGrid(self, m, n, k):
        if comb(m + n - 2, m - 1) < k:
            return []
        grid = [["#"] * n for _ in range(m)]
        if k == 1:
            h = w = 1
        elif n >= k:
            h, w = 2, k
        elif m >= k:
            h, w = k, 2
        else:
            h = w = 3
        for i in range(h):
            for j in range(w):
                grid[i][j] = "."
        if h == w == 3:
            grid[0][2] = grid[2][0] = "#"
        for j in range(w - 1, n):
            grid[h - 1][j] = "."
        for i in range(h - 1, m):
            grid[i][n - 1] = "."
        return ["".join(row) for row in grid]
