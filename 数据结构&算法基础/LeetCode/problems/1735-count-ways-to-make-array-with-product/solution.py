from math import comb
from functools import lru_cache


class Solution:
    def waysToFillArray(self, queries):
        @lru_cache(None)
        def factors(k):
            out = []
            d = 2
            while d * d <= k:
                power = 0
                while k % d == 0:
                    power += 1
                    k //= d
                if power:
                    out.append(power)
                d += 1 if d == 2 else 2
            if k > 1:
                out.append(1)
            return out

        ans = []
        for n, k in queries:
            count = 1
            for p in factors(k):
                count = count * comb(n - 1 + p, p) % 1000000007
            ans.append(count)
        return ans
