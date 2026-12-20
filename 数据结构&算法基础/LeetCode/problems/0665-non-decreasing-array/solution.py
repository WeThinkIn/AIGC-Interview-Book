class Solution:
    def checkPossibility(self, nums):
        changed = False
        prev = nums[0]
        for i in range(1, len(nums)):
            x = nums[i]
            if x >= prev:
                prev = x
                continue
            if changed:
                return False
            changed = True
            if i == 1 or nums[i - 2] <= x:
                prev = x
        return True
