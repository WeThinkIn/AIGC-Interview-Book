class Solution:
    def largestIsland(self, grid):
        n = len(grid)
        area = [0, 0]
        for i, row in enumerate(grid):
            for j, x in enumerate(row):
                if x != 1:
                    continue
                label = len(area)
                grid[i][j] = label
                cells = [(i, j)]
                for a, b in cells:
                    for u, v in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
                        if 0 <= u < n and 0 <= v < n and grid[u][v] == 1:
                            grid[u][v] = label
                            cells.append((u, v))
                area.append(len(cells))
        best = max(area)
        for i, row in enumerate(grid):
            for j, x in enumerate(row):
                if x != 0:
                    continue
                near = {
                    grid[a][b]
                    for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1))
                    if 0 <= a < n and 0 <= b < n
                }
                best = max(best, 1 + sum(area[t] for t in near))
        return best
