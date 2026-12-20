class Solution:
    def minimumMoves(self, grid):
        n = len(grid)
        start = (0, 0, 0)
        seen = {start}
        q = [start]
        dist = 0
        while q:
            nxt = []

            def add(x, y, d):
                state = (x, y, d)
                if state not in seen:
                    seen.add(state)
                    nxt.append(state)

            for x, y, d in q:
                if (x, y, d) == (n - 1, n - 2, 0):
                    return dist
                if d == 0:
                    if y + 2 < n and not grid[x][y + 2]:
                        add(x, y + 1, 0)
                    if x + 1 < n and not grid[x + 1][y] and not grid[x + 1][y + 1]:
                        add(x + 1, y, 0)
                        add(x, y, 1)
                else:
                    if x + 2 < n and not grid[x + 2][y]:
                        add(x + 1, y, 1)
                    if y + 1 < n and not grid[x][y + 1] and not grid[x + 1][y + 1]:
                        add(x, y + 1, 1)
                        add(x, y, 0)
            q = nxt
            dist += 1
        return -1
