class Solution:
    def isPossibleToCutPath(self, grid):
        m, n = len(grid), len(grid[0])
        for i, row in enumerate(grid):
            for j, x in enumerate(row):
                if (
                    x
                    and (i or j)
                    and not ((i and grid[i - 1][j]) or (j and row[j - 1]))
                ):
                    row[j] = 0
        if not grid[-1][-1]:
            return True
        count = [0] * (m + n - 1)
        for i in range(m - 1, -1, -1):
            row = grid[i]
            for j in range(n - 1, -1, -1):
                if not row[j]:
                    continue
                if (
                    (i == m - 1 and j == n - 1)
                    or (i + 1 < m and grid[i + 1][j])
                    or (j + 1 < n and row[j + 1])
                ):
                    count[i + j] += 1
                else:
                    row[j] = 0
        return 1 in count[1:-1]
