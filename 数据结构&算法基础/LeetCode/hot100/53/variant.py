from itertools import accumulate


class Solution:
    def maxSubArray(self, nums: list[int]) -> int:
        best = nums[0]
        least = 0
        for total in accumulate(nums):
            if total - least > best:
                best = total - least
            if total < least:
                least = total
        return best
