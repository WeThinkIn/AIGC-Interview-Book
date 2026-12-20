class Solution:
    def getMinDistance(self, nums, target, start):
        for d in range(max(start + 1, len(nums) - start)):
            if start >= d and nums[start - d] == target:
                return d
            if start + d < len(nums) and nums[start + d] == target:
                return d
