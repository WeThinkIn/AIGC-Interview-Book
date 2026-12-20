class Solution:
    def isInterleave(self, s1: str, s2: str, s3: str) -> bool:
        if len(s1) + len(s2) != len(s3):
            return False
        if len(s1) < len(s2):
            s1, s2 = s2, s1
        dp = [True] + [False] * len(s2)
        for j, ch in enumerate(s2, 1):
            dp[j] = dp[j - 1] and ch == s3[j - 1]
        for i, x in enumerate(s1, 1):
            dp[0] = dp[0] and x == s3[i - 1]
            for j, y in enumerate(s2, 1):
                ch = s3[i + j - 1]
                dp[j] = (dp[j] and x == ch) or (dp[j - 1] and y == ch)
        return dp[-1]
