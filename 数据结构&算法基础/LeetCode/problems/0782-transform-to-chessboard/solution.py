class Solution:
    def movesToChessboard(self, board):
        n = len(board)
        first = board[0]
        flipped = [1 - x for x in first]
        for row in board:
            if row != first and row != flipped:
                return -1

        def moves(seq):
            count = sum(seq)
            if abs(n - 2 * count) > 1:
                return -1
            wrong = sum(x != (i & 1) for i, x in enumerate(seq))
            if n & 1:
                return (n - wrong if count > n // 2 else wrong) // 2
            return min(wrong, n - wrong) // 2

        rows = moves([row[0] for row in board])
        cols = moves(first)
        return rows + cols if rows >= 0 and cols >= 0 else -1
