class Solution:
    def countBattleships(self, board):
        return sum(
            cell == "X"
            and (i == 0 or board[i - 1][j] == ".")
            and (j == 0 or row[j - 1] == ".")
            for i, row in enumerate(board)
            for j, cell in enumerate(row)
        )
