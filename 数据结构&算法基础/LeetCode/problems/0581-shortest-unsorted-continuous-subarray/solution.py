class Solution:
    def findUnsortedSubarray(self, nums):
        hi, lo = nums[0], nums[-1]
        end = -1
        start = 0
        for i, x in enumerate(nums):
            if x < hi:
                end = i
            else:
                hi = x
        if end < 0:
            return 0
        for i in range(len(nums) - 1, -1, -1):
            if nums[i] > lo:
                start = i
            else:
                lo = nums[i]
        return end - start + 1
