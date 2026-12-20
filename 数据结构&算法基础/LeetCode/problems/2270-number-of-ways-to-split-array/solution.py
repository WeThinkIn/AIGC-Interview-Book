class Solution:
    def waysToSplitArray(self, nums):
        total = sum(nums)
        count = left = 0
        for i in range(len(nums) - 1):
            left += nums[i]
            count += 2 * left >= total
        return count
