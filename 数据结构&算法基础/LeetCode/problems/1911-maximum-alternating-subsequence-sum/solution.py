class Solution:
    def maxAlternatingSum(self, nums):
        best = nums[0]
        for i in range(1, len(nums)):
            if nums[i] > nums[i - 1]:
                best += nums[i] - nums[i - 1]
        return best
