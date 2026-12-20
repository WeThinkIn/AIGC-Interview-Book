class Solution:
    def solve(self, board):
        m, n = len(board), len(board[0])
        stack = []

        def mark(i, j):
            if board[i][j] == "O":
                board[i][j] = "#"
                stack.append((i, j))

        for i in range(m):
            mark(i, 0)
            mark(i, n - 1)
        for j in range(n):
            mark(0, j)
            mark(m - 1, j)
        while stack:
            i, j = stack.pop()
            if i:
                mark(i - 1, j)
            if i + 1 < m:
                mark(i + 1, j)
            if j:
                mark(i, j - 1)
            if j + 1 < n:
                mark(i, j + 1)
        for row in board:
            for j, x in enumerate(row):
                row[j] = "O" if x == "#" else "X"
