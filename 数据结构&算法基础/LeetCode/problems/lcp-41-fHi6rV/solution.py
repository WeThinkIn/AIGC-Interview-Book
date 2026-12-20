class Solution:
    def flipChess(self, chessboard):
        m, n = len(chessboard), len(chessboard[0])
        dirs = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]

        def place(i, j):
            grid = [list(row) for row in chessboard]
            grid[i][j] = "X"
            stack = [(i, j)]
            count = 0
            while stack:
                x, y = stack.pop()
                for a, b in dirs:
                    u, v = x + a, y + b
                    while 0 <= u < m and 0 <= v < n and grid[u][v] == "O":
                        u += a
                        v += b
                    if 0 <= u < m and 0 <= v < n and grid[u][v] == "X":
                        u -= a
                        v -= b
                        while (u, v) != (x, y):
                            grid[u][v] = "X"
                            stack.append((u, v))
                            count += 1
                            u -= a
                            v -= b
            return count

        return max(
            place(i, j) for i in range(m) for j in range(n) if chessboard[i][j] == "."
        )
