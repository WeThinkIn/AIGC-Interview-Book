class Solution:
    def longestPalindrome(self, word1, word2):
        s = word1 + word2
        h, n = len(word1), len(s)
        dp = [1] * n
        best = 0
        for i in range(n - 2, -1, -1):
            inner = 0
            x = s[i]
            for j in range(i + 1, n):
                old = dp[j]
                if x == s[j]:
                    dp[j] = inner + 2
                    if i < h <= j and dp[j] > best:
                        best = dp[j]
                elif dp[j - 1] > old:
                    dp[j] = dp[j - 1]
                inner = old
        return best
