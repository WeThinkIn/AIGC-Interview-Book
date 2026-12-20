from collections import Counter


class Solution:
    def majorityElement(self, nums):
        bound = len(nums) // 3
        return [v for v, f in Counter(nums).items() if f > bound]
