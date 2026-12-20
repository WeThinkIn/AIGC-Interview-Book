class Solution:
    def maximumDifference(self, nums):
        low = nums[0]
        best = -1
        for x in nums:
            if x < low:
                low = x
            elif x > low and x - low > best:
                best = x - low
        return best
