class Solution:
    def getBiggestThree(self, grid):
        m, n = len(grid), len(grid[0])
        dr = [[0] * (n + 2) for _ in range(m + 1)]
        dl = [[0] * (n + 2) for _ in range(m + 1)]
        top = set()
        for i, row in enumerate(grid, 1):
            for j, x in enumerate(row, 1):
                dr[i][j] = x + dr[i - 1][j - 1]
                dl[i][j] = x + dl[i - 1][j + 1]
                top.add(x)
                if len(top) > 3:
                    top.remove(min(top))
        for i in range(1, m - 1):
            for j in range(2, n):
                for r in range(1, min((m - i) // 2, j - 1, n - j) + 1):
                    mid = i + r
                    bottom = mid + r
                    score = dr[mid][j + r] - dr[i][j] + dl[mid][j - r] - dl[i][j]
                    score += (
                        dr[bottom][j] - dr[mid][j - r] + dl[bottom][j] - dl[mid][j + r]
                    )
                    score += grid[i - 1][j - 1] - grid[bottom - 1][j - 1]
                    top.add(score)
                    if len(top) > 3:
                        top.remove(min(top))
        return sorted(top, reverse=True)
