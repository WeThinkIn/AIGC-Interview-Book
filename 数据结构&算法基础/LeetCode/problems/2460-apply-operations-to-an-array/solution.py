class Solution:
    def applyOperations(self, nums):
        n = len(nums)
        write = 0
        for i in range(n):
            if i + 1 < n and nums[i] == nums[i + 1]:
                nums[i] *= 2
                nums[i + 1] = 0
            if nums[i]:
                nums[write] = nums[i]
                write += 1
        for j in range(write, n):
            nums[j] = 0
        return nums
