class Solution:
    def maxAscendingSum(self, nums):
        prev = cur = best = 0
        for x in nums:
            cur = cur + x if x > prev else x
            best = max(cur, best)
            prev = x
        return best
