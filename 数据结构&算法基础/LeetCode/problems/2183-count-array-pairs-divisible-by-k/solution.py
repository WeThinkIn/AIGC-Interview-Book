from collections import Counter
from math import gcd


class Solution:
    def countPairs(self, nums, k):
        groups = Counter(gcd(x, k) for x in nums)
        items = list(groups.items())
        ans = 0
        for i, (x, count) in enumerate(items):
            need = k // x
            if x % need == 0:
                ans += count * (count - 1) // 2
            for j in range(i):
                y, c = items[j]
                if y % need == 0:
                    ans += count * c
        return ans
