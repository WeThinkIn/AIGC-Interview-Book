class Solution:
    def findDisappearedNumbers(self, nums):
        for x in nums:
            j = abs(x) - 1
            if nums[j] > 0:
                nums[j] = -nums[j]
        return [i + 1 for i, x in enumerate(nums) if x > 0]
