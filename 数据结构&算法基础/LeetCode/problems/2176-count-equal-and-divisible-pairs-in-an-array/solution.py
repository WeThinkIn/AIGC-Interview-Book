from collections import defaultdict, Counter
from math import gcd


class Solution:
    def countPairs(self, nums, k):
        seen = defaultdict(Counter)
        ans = 0
        for i, x in enumerate(nums):
            d = gcd(i, k)
            need = k // d
            freq = seen[x]
            ans += sum(c for f, c in freq.items() if f % need == 0)
            freq[d] += 1
        return ans
