class Solution:
    def moveZeroes(self, nums):
        try:
            gap = nums.index(0)
        except ValueError:
            return
        for i in range(gap + 1, len(nums)):
            if nums[i]:
                nums[gap], nums[i] = nums[i], 0
                gap += 1
