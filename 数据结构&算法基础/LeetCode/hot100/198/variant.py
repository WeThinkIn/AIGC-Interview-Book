class Solution:
    def rob(self, nums):
        gain = best = 0
        for x in nums:
            gain = x - gain if x > gain else 0
            best += gain
        return best
