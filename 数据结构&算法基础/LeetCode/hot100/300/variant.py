from bisect import bisect_left


class Solution:
    def lengthOfLIS(self, nums):
        size = 0
        for x in nums:
            pos = bisect_left(nums, x, 0, size)
            nums[pos] = x
            if pos == size:
                size += 1
        return size
