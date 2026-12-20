class Solution:
    def countUnguarded(self, m, n, guards, walls):
        cells = [bytearray(n) for _ in range(m)]
        for r, c in guards:
            cells[r][c] = 2
        for r, c in walls:
            cells[r][c] = 2
        left = m * n - len(guards) - len(walls)
        for r, c in guards:
            for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                i, j = r + dr, c + dc
                while 0 <= i < m and 0 <= j < n and cells[i][j] != 2:
                    if cells[i][j] == 0:
                        cells[i][j] = 1
                        left -= 1
                    i += dr
                    j += dc
        return left
