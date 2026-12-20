class Solution:
    def canBeIncreasing(self, nums):
        prev = nums[0]
        used = False
        for i in range(1, len(nums)):
            x = nums[i]
            if x <= prev:
                if used:
                    return False
                used = True
                if i >= 2 and nums[i - 2] >= x:
                    continue
            prev = x
        return True
