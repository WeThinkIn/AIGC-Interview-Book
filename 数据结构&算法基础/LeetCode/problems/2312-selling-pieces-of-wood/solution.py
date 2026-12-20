class Solution:
    def sellingWood(self, m, n, prices):
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for h, w, v in prices:
            dp[h][w] = v
        for h in range(1, m + 1):
            row = dp[h]
            for w in range(1, n + 1):
                best = row[w]
                for r in range(1, h // 2 + 1):
                    cand = dp[r][w] + dp[h - r][w]
                    if cand > best:
                        best = cand
                for c in range(1, w // 2 + 1):
                    cand = row[c] + row[w - c]
                    if cand > best:
                        best = cand
                row[w] = best
        return dp[m][n]
