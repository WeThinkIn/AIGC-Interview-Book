from collections import Counter
from itertools import accumulate


class Solution:
    def sumOfFlooredPairs(self, nums):
        freq = Counter(nums)
        u = max(nums)
        s = list(accumulate((freq[i] for i in range(1, u + 1)), initial=0))
        ans = 0
        for d, c in freq.items():
            ans += c * sum(len(nums) - s[j - 1] for j in range(d, u + 1, d))
        return ans % 1000000007
