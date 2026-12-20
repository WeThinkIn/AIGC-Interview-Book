class Solution:
    def shortestPath(self, grid, k):
        m, n = len(grid), len(grid[0])
        if k >= m + n - 3:
            return m + n - 2
        best = [[-1] * n for _ in grid]
        best[0][0] = k
        q = [(0, 0, k)]
        dist = 0
        while q:
            nxt = []
            for x, y, left in q:
                if x == m - 1 and y == n - 1:
                    return dist
                for a, b in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                    if 0 <= a < m and 0 <= b < n:
                        v = left - grid[a][b]
                        if v > best[a][b]:
                            best[a][b] = v
                            nxt.append((a, b, v))
            q = nxt
            dist += 1
        return -1
