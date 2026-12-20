class Solution:
    def minPatches(self, nums, n):
        miss = 1
        i = added = 0
        while miss <= n:
            if i < len(nums) and nums[i] <= miss:
                miss += nums[i]
                i += 1
            else:
                miss *= 2
                added += 1
        return added
