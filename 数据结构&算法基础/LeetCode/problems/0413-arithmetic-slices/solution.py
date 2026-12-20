class Solution:
    def numberOfArithmeticSlices(self, nums):
        ans = tail = 0
        for i in range(2, len(nums)):
            if nums[i] - nums[i - 1] == nums[i - 1] - nums[i - 2]:
                tail += 1
                ans += tail
            else:
                tail = 0
        return ans
