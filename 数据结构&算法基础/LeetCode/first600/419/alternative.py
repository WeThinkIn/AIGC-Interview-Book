class Solution:
    def countBattleships(self, board):
        ans = 0
        prev = None
        for row in board:
            last = "."
            for j, c in enumerate(row):
                if c == "X" and last == "." and (prev is None or prev[j] == "."):
                    ans += 1
                last = c
            prev = row
        return ans
