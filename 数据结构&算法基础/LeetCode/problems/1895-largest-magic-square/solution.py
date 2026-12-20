class Solution:
    def largestMagicSquare(self, grid):
        m, n = len(grid), len(grid[0])
        rs = [[0] * (n + 1) for _ in range(m)]
        cs = [[0] * n for _ in range(m + 1)]
        diag = [[0] * (n + 1) for _ in range(m + 1)]
        anti = [[0] * (n + 1) for _ in range(m + 1)]
        for i, row in enumerate(grid):
            for j, x in enumerate(row):
                rs[i][j + 1] = rs[i][j] + x
                cs[i + 1][j] = cs[i][j] + x
                diag[i + 1][j + 1] = diag[i][j] + x
                anti[i + 1][j] = anti[i][j + 1] + x
        for d in range(min(m, n), 1, -1):
            for i in range(m - d + 1):
                for j in range(n - d + 1):
                    s = diag[i + d][j + d] - diag[i][j]
                    if anti[i + d][j] - anti[i][j + d] != s:
                        continue
                    if all(
                        rs[i + k][j + d] - rs[i + k][j]
                        == s
                        == cs[i + d][j + k] - cs[i][j + k]
                        for k in range(d)
                    ):
                        return d
        return 1
