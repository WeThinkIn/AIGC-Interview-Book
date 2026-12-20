class Solution:
    def numMusicPlaylists(self, n, goal, k):
        mod = 10**9 + 7
        dp = [1] + [0] * n
        for size in range(1, goal + 1):
            for j in range(min(size, n), 0, -1):
                dp[j] = (dp[j - 1] * (n - j + 1) + dp[j] * max(0, j - k)) % mod
            dp[0] = 0
        return dp[n]
