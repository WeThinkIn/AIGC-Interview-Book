class Solution:
    def checkMove(self, board, rMove, cMove, color):
        opposite = "B" if color == "W" else "W"
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if not dx and not dy:
                    continue
                i, j = rMove + dx, cMove + dy
                steps = 0
                while 0 <= i < 8 and 0 <= j < 8 and board[i][j] == opposite:
                    i += dx
                    j += dy
                    steps += 1
                if steps and 0 <= i < 8 and 0 <= j < 8 and board[i][j] == color:
                    return True
        return False
