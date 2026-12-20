class Solution:
    def maxAbsoluteSum(self, nums):
        s = hi = lo = 0
        for x in nums:
            s += x
            if s > hi:
                hi = s
            elif s < lo:
                lo = s
        return hi - lo
