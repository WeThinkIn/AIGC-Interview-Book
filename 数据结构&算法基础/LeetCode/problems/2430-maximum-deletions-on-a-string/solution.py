class Solution:
    def deleteString(self, s):
        n = len(s)
        if s.count(s[0]) == n:
            return n
        dp = [1] * n
        lcp = [0] * (n + 1)
        for i in range(n - 2, -1, -1):
            best = 1
            for j in range(i + 1, n):
                if s[i] == s[j]:
                    length = lcp[j + 1] + 1
                    lcp[j] = length
                    if length >= j - i and dp[j] + 1 > best:
                        best = dp[j] + 1
                else:
                    lcp[j] = 0
            dp[i] = best
        return dp[0]
