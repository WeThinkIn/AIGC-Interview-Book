from bisect import bisect_right


class Solution:
    def nextPermutation(self, nums):
        n = len(nums)
        start = n - 1
        while start and nums[start - 1] >= nums[start]:
            start -= 1
        l, r = start, n - 1
        while l < r:
            nums[l], nums[r] = nums[r], nums[l]
            l += 1
            r -= 1
        if start:
            i = start - 1
            j = bisect_right(nums, nums[i], start)
            nums[i], nums[j] = nums[j], nums[i]
