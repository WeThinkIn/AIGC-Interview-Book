class Solution:
    def validTicTacToe(self, board):
        lines = list(board) + ["".join(t) for t in zip(*board)]
        lines.extend(
            (
                "".join(board[i][i] for i in range(3)),
                "".join(board[i][2 - i] for i in range(3)),
            )
        )
        s = "".join(board)
        diff = s.count("X") - s.count("O")
        if diff not in (0, 1):
            return False
        if "XXX" in lines and diff != 1:
            return False
        if "OOO" in lines and diff != 0:
            return False
        return True
