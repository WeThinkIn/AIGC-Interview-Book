class Solution:
    def maxDistance(self, grid):
        n = len(grid)
        q = [(i, j) for i, row in enumerate(grid) for j, x in enumerate(row) if x]
        if not q or len(q) == n * n:
            return -1
        d = -1
        while q:
            d += 1
            nxt = []
            for i, j in q:
                for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                    if 0 <= a < n and 0 <= b < n and not grid[a][b]:
                        grid[a][b] = 1
                        nxt.append((a, b))
            q = nxt
        return d
