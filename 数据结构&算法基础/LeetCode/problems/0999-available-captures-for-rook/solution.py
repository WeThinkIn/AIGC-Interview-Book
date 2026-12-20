class Solution:
    def numRookCaptures(self, board):
        i, j = next((i, row.index("R")) for i, row in enumerate(board) if "R" in row)
        total = 0
        for dx, dy in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            x, y = i + dx, j + dy
            while 0 <= x < 8 and 0 <= y < 8:
                c = board[x][y]
                if c != ".":
                    total += c == "p"
                    break
                x += dx
                y += dy
        return total
