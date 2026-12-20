class Solution:
    def longestValidParentheses(self, s: str):
        dp = [0] * (len(s) + 1)
        best = 0
        for i, c in enumerate(s):
            if c == ")":
                j = i - dp[i] - 1
                if j >= 0 and s[j] == "(":
                    value = dp[i] + 2 + dp[j]
                    dp[i + 1] = value
                    if value > best:
                        best = value
        return best
