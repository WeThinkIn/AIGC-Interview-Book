from collections import Counter


class Solution:
    def numberOfPairs(self, nums):
        left = sum(x % 2 for x in Counter(nums).values())
        return [(len(nums) - left) // 2, left]
