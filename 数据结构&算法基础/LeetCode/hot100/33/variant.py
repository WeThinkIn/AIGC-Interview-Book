from bisect import bisect_left


class Solution:
    def search(self, nums, target):
        last = nums[-1]
        pivot = bisect_left(nums, True, key=lambda x: x <= last)
        lo, hi = (pivot, len(nums)) if target <= last else (0, pivot)
        i = bisect_left(nums, target, lo, hi)
        return i if i < hi and nums[i] == target else -1
