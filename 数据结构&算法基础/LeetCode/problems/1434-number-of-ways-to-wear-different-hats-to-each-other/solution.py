class Solution:
    def numberWays(self, hats):
        mod = 1000000007
        eligible = [0] * 41
        for i, row in enumerate(hats):
            for h in row:
                eligible[h] |= 1 << i
        full = (1 << len(hats)) - 1
        dp = [0] * (full + 1)
        dp[0] = 1
        for group in eligible:
            if not group:
                continue
            for mask in range(full, 0, -1):
                options = group & mask
                total = dp[mask]
                while options:
                    low = options & -options
                    total += dp[mask ^ low]
                    options -= low
                dp[mask] = total % mod
        return dp[-1]
