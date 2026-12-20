from itertools import accumulate


class Solution:
    def minimumDeleteSum(self, s1, s2):
        if len(s1) < len(s2):
            s1, s2 = s2, s1
        b = list(map(ord, s2))
        dp = list(accumulate(b, initial=0))
        for x in map(ord, s1):
            diag = dp[0]
            dp[0] += x
            left = dp[0]
            for j, y in enumerate(b, 1):
                up = dp[j]
                if x == y:
                    left = diag
                else:
                    u = up + x
                    left += y
                    if u < left:
                        left = u
                dp[j], diag = left, up
        return dp[-1]
