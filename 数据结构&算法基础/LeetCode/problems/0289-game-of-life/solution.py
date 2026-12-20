class Solution:
    def gameOfLife(self, board):
        m, n = len(board), len(board[0])
        for i, row in enumerate(board):
            for j in range(n):
                total = -(row[j] & 1)
                for x in range(max(i - 1, 0), min(i + 2, m)):
                    for y in range(max(j - 1, 0), min(j + 2, n)):
                        total += board[x][y] & 1
                if total == 3 or (total == 2 and row[j] & 1):
                    row[j] |= 2
        for row in board:
            for j in range(n):
                row[j] >>= 1
