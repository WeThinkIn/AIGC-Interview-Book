from math import isqrt


class Solution:
    def sumFourDivisors(self, nums):
        n = max(nums)
        small = list(range(n + 1))
        for p in range(2, isqrt(n) + 1):
            if small[p] != p:
                continue
            for x in range(p * p, n + 1, p):
                if small[x] == x:
                    small[x] = p
        ans = 0
        for x in nums:
            if x < 6:
                continue
            p = small[x]
            q = x // p
            if q != p and q > 1 and small[q] == q:
                ans += (p + 1) * (q + 1)
            elif q == p * p:
                ans += 1 + p + q + x
        return ans
