class Solution:
    def firstMissingPositive(self, nums):
        n = len(nums)
        if 1 not in nums:
            return 1
        for i, x in enumerate(nums):
            if x < 1 or x > n:
                nums[i] = 1
        for x in nums:
            i = abs(x) - 1
            if nums[i] > 0:
                nums[i] = -nums[i]
        for i, x in enumerate(nums, 1):
            if x > 0:
                return i
        return n + 1
