from bisect import bisect_left, bisect_right


class Solution:
    def searchRange(self, nums, target):
        lo = bisect_left(nums, target)
        if lo == len(nums) or nums[lo] != target:
            return [-1, -1]
        return [lo, bisect_right(nums, target, lo) - 1]
