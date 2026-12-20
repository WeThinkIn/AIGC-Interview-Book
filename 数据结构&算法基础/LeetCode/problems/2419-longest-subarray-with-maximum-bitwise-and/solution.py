class Solution:
    def longestSubarray(self, nums):
        peak = run = best = 0
        for x in nums:
            if x > peak:
                peak = x
                run = best = 1
            elif x == peak:
                run += 1
                best = max(run, best)
            else:
                run = 0
        return best
