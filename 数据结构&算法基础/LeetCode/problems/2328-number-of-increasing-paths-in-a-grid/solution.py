class Solution:
    def countPaths(self, grid):
        m, n = len(grid), len(grid[0])
        indeg = [bytearray(n) for _ in range(m)]
        dp = [[1] * n for _ in range(m)]
        q = []
        for i, row in enumerate(grid):
            for j, x in enumerate(row):
                degree = (
                    (i > 0 and grid[i - 1][j] < x)
                    + (j > 0 and row[j - 1] < x)
                    + (i + 1 < m and grid[i + 1][j] < x)
                    + (j + 1 < n and row[j + 1] < x)
                )
                if degree:
                    indeg[i][j] = degree
                else:
                    q.append((i, j))
        total = 0
        mod = 1000000007
        for i, j in q:
            x = grid[i][j]
            ways = dp[i][j] % mod
            total += ways
            for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if 0 <= a < m and 0 <= b < n and grid[a][b] > x:
                    dp[a][b] += ways
                    indeg[a][b] -= 1
                    if not indeg[a][b]:
                        q.append((a, b))
        return total % mod
