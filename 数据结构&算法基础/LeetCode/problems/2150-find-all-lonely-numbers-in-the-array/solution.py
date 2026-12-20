from collections import Counter


class Solution:
    def findLonely(self, nums):
        freq = Counter(nums)
        return [
            x
            for x, v in freq.items()
            if v == 1 and x - 1 not in freq and x + 1 not in freq
        ]
