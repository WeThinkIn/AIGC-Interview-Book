class Solution:
    def numEnclaves(self, grid):
        m, n = len(grid), len(grid[0])
        q = []

        def add(i, j):
            if grid[i][j]:
                q.append((i, j))
                grid[i][j] = 0

        for i in range(m):
            add(i, 0)
            add(i, n - 1)
        for j in range(n):
            add(0, j)
            add(m - 1, j)
        for i, j in q:
            if i:
                add(i - 1, j)
            if j:
                add(i, j - 1)
            if i + 1 < m:
                add(i + 1, j)
            if j + 1 < n:
                add(i, j + 1)
        return sum(map(sum, grid))
