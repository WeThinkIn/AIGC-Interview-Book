from collections import Counter


class Solution:
    def maximizeGreatness(self, nums):
        return len(nums) - max(Counter(nums).values())
