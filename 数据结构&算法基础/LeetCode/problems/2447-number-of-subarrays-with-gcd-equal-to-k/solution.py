from math import gcd


class Solution:
    def subarrayGCD(self, nums, k):
        groups = {}
        ans = 0
        for x in nums:
            if x % k:
                groups = {}
                continue
            x //= k
            updated = {x: 1}
            for old, c in groups.items():
                g = gcd(old, x)
                updated[g] = updated.get(g, 0) + c
            ans += updated.get(1, 0)
            groups = updated
        return ans
