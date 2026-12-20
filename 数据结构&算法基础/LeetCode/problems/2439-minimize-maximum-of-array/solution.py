class Solution:
    def minimizeArrayValue(self, nums):
        s = best = 0
        for i, x in enumerate(nums, 1):
            s += x
            bound = (s + i - 1) // i
            if bound > best:
                best = bound
        return best
