class Solution:
    def findMaxConsecutiveOnes(self, nums):
        left = best = 0
        last = -1
        for i, v in enumerate(nums):
            if v == 0:
                left = last + 1
                last = i
            best = max(best, i - left + 1)
        return best
