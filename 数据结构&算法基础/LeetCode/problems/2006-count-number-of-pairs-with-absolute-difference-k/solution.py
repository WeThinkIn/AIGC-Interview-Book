from collections import Counter


class Solution:
    def countKDifference(self, nums, k):
        freq = Counter(nums)
        return sum(c * freq.get(x + k, 0) for x, c in freq.items())
