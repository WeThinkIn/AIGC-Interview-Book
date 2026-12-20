class Solution:
    def shortestBridge(self, grid):
        n = len(grid)
        seed = next(
            (i, j) for i, row in enumerate(grid) for j, x in enumerate(row) if x
        )
        q = [seed]
        grid[seed[0]][seed[1]] = 2

        def around(i, j):
            for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                if 0 <= a < n and 0 <= b < n:
                    yield a, b

        for i, j in q:
            for a, b in around(i, j):
                if grid[a][b] == 1:
                    grid[a][b] = 2
                    q.append((a, b))
        dist = 0
        while q:
            layer = []
            for i, j in q:
                for a, b in around(i, j):
                    if grid[a][b] == 1:
                        return dist
                    if grid[a][b] == 0:
                        grid[a][b] = 2
                        layer.append((a, b))
            q = layer
            dist += 1
