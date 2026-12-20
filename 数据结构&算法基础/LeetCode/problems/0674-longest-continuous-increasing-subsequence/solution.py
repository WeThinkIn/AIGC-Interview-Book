class Solution:
    def findLengthOfLCIS(self, nums):
        best = run = 1
        for i in range(1, len(nums)):
            run = run + 1 if nums[i] > nums[i - 1] else 1
            if run > best:
                best = run
        return best
