class Solution:
    def findMaxForm(self, strs, m, n):
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for word in strs:
            zero = word.count("0")
            one = len(word) - zero
            for i in range(m, zero - 1, -1):
                row = dp[i]
                prev = dp[i - zero]
                for j in range(n, one - 1, -1):
                    if prev[j - one] >= row[j]:
                        row[j] = prev[j - one] + 1
        return dp[m][n]
