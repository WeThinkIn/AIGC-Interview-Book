class Solution:
    def distinctAverages(self, nums):
        nums.sort()
        return len({nums[i] + nums[-i - 1] for i in range(len(nums) // 2)})
