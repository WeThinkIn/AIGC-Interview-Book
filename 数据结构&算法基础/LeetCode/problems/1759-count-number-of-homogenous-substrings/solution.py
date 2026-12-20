from itertools import groupby


class Solution:
    def countHomogenous(self, s):
        ans = 0
        for _, g in groupby(s):
            n = sum(1 for _ in g)
            ans += n * (n + 1) // 2
        return ans % 1000000007
