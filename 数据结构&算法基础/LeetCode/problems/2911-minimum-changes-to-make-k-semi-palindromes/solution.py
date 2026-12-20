class Solution:
    def minimumChanges(self, s, k):
        n = len(s)
        diff = [[]]
        for gap in range(1, n):
            prefix = [0]
            for i in range(n - gap):
                prefix.append(prefix[-1] + (s[i] != s[i + gap]))
            diff.append(prefix)
        cost = [[n] * (n + 1) for _ in range(n)]
        for d in range(1, n // 2 + 1):
            history = [[0] * (n + 1), [0] * (n + 1)]
            for blocks in range(2, n // d + 1):
                size = blocks * d
                sums = diff[size - d]
                prev = history[blocks & 1]
                row = []
                for i in range(n - size + 1):
                    value = sums[i + d] - sums[i] + prev[i + d]
                    row.append(value)
                    if value < cost[i][i + size]:
                        cost[i][i + size] = value
                history[blocks & 1] = row
        dp = [0] + [n] * n
        for parts in range(1, k + 1):
            nxt = [n] * (n + 1)
            for j in range(2 * parts, n - 2 * (k - parts) + 1):
                nxt[j] = min(dp[i] + cost[i][j] for i in range(2 * (parts - 1), j - 1))
            dp = nxt
        return dp[n]
