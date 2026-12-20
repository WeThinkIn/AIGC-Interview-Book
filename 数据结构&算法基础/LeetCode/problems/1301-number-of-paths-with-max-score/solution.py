class Solution:
    def pathsWithMaxScore(self, board):
        n = len(board)
        dp = [(-1, 0)] * (n + 1)
        mod = 1_000_000_007
        for i in range(n - 1, -1, -1):
            diag = (-1, 0)
            for j in range(n - 1, -1, -1):
                down = dp[j]
                c = board[i][j]
                if c == "X":
                    dp[j] = (-1, 0)
                elif c == "S":
                    dp[j] = (0, 1)
                else:
                    prev = (down, dp[j + 1], diag)
                    best = max(x[0] for x in prev)
                    if best == -1:
                        dp[j] = (-1, 0)
                    else:
                        count = sum(v for k, v in prev if k == best)
                        dp[j] = best + (0 if c == "E" else int(c)), count % mod
                diag = down
        return [max(0, dp[0][0]), dp[0][1]]
