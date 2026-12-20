class Solution:
    def findClosestNumber(self, nums):
        best = nums[0]
        for x in nums:
            if abs(x) < abs(best) or x == -best and x > 0:
                best = x
        return best
