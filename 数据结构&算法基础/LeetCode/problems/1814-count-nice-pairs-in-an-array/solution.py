from collections import Counter


class Solution:
    def countNicePairs(self, nums):
        counts = Counter(x - int(str(x)[::-1]) for x in nums)
        return sum(c * (c - 1) // 2 for c in counts.values()) % 1000000007
