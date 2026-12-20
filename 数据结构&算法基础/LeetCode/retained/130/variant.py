class Solution:
    def solve(self, board):
        m, n = len(board), len(board[0])
        if min(m, n) < 3:
            return
        todo = [(i, j) for i in (0, m - 1) for j in range(n)]
        todo.extend((i, j) for j in (0, n - 1) for i in range(1, m - 1))
        while todo:
            i, j = todo.pop()
            row = board[i]
            if row[j] != "O":
                continue
            while j > 0 and row[j - 1] == "O":
                j -= 1
            while j < n and row[j] == "O":
                row[j] = "#"
                if i and board[i - 1][j] == "O":
                    todo.append((i - 1, j))
                if i + 1 < m and board[i + 1][j] == "O":
                    todo.append((i + 1, j))
                j += 1
        for row in board:
            row[:] = ["O" if v == "#" else "X" for v in row]
