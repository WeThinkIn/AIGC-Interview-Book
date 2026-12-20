from math import gcd


class Solution:
    def countDifferentSubsequenceGCDs(self, nums):
        u = max(nums)
        present = bytearray(u + 1)
        for x in nums:
            present[x] = 1
        ans = 0
        for d in range(1, u + 1):
            if present[d]:
                ans += 1
                continue
            g = 0
            for v in range(2 * d, u + 1, d):
                if present[v]:
                    g = gcd(g, v)
                    if g == d:
                        ans += 1
                        break
        return ans
