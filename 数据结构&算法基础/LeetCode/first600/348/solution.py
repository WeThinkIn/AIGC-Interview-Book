class TicTacToe:
    def __init__(self, n):
        self.n = n
        self.rows = [0] * n
        self.cols = [0] * n
        self.main = self.other = 0

    def move(self, row, col, player):
        step = 1 if player == 1 else -1
        self.rows[row] += step
        self.cols[col] += step
        if row == col:
            self.main += step
        if row + col == self.n - 1:
            self.other += step
        if self.n in (
            abs(self.rows[row]),
            abs(self.cols[col]),
            abs(self.main),
            abs(self.other),
        ):
            return player
        return 0
