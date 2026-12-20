class Solution:
    def colorBorder(self, grid, row, col, color):
        m, n = len(grid), len(grid[0])
        old = grid[row][col]
        if old == color:
            return grid
        seen = {(row, col)}
        q = [(row, col)]
        border = []
        for i, j in q:
            on = False
            for x, y in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                if not (0 <= x < m and 0 <= y < n) or grid[x][y] != old:
                    on = True
                elif (x, y) not in seen:
                    seen.add((x, y))
                    q.append((x, y))
            if on:
                border.append((i, j))
        for i, j in border:
            grid[i][j] = color
        return grid
