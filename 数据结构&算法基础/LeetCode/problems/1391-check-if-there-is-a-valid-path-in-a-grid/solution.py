class Solution:
    def hasValidPath(self, grid):
        m, n = len(grid), len(grid[0])
        doors = ((), (1, 3), (0, 2), (2, 3), (1, 2), (3, 0), (0, 1))
        dr = (-1, 0, 1, 0)
        dc = (0, 1, 0, -1)
        for first in doors[grid[0][0]]:
            r = c = 0
            direction = first
            while True:
                if r == m - 1 and c == n - 1:
                    return True
                r += dr[direction]
                c += dc[direction]
                if not (0 <= r < m and 0 <= c < n) or (r == 0 and c == 0):
                    break
                x, y = doors[grid[r][c]]
                enter = direction ^ 2
                if x == enter:
                    direction = y
                elif y == enter:
                    direction = x
                else:
                    break
        return False
