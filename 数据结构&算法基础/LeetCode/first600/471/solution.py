class Solution:
    def encode(self, s):
        n = len(s)
        dp = [[""] * (n + 1) for _ in range(n)]
        for i in range(n - 1, -1, -1):
            for j in range(i + 1, n + 1):
                raw = s[i:j]
                best = raw
                length = j - i
                if length > 4:
                    unit = (raw + raw).find(raw, 1)
                    for step in range(unit, length, unit):
                        if length % step == 0:
                            trial = f"{length // step}[{dp[i][i + step]}]"
                            if len(trial) < len(best):
                                best = trial
                    for k in range(i + 1, j):
                        if len(dp[i][k]) + len(dp[k][j]) < len(best):
                            best = dp[i][k] + dp[k][j]
                dp[i][j] = best
        return dp[0][n]
