class Solution:
    def findSubarrays(self, nums):
        seen = set()
        for i in range(1, len(nums)):
            value = nums[i - 1] + nums[i]
            if value in seen:
                return True
            seen.add(value)
        return False
