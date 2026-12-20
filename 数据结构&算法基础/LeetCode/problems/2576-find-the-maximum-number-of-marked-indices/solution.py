class Solution:
    def maxNumOfMarkedIndices(self, nums):
        nums.sort()
        m = len(nums) // 2
        j = 0
        for i in range(len(nums) - m, len(nums)):
            if nums[j] * 2 <= nums[i]:
                j += 1
        return 2 * j
