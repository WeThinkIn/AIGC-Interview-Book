from itertools import accumulate


class Solution:
    def numPermsDISequence(self, s):
        mod = 10**9 + 7
        dp = [1]
        for sign in s:
            if sign == "I":
                dp = [0] + [x % mod for x in accumulate(dp)]
            else:
                dp = [x % mod for x in accumulate(reversed(dp))][::-1] + [0]
        return sum(dp) % mod
