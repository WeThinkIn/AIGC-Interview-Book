class Solution:
    def maxSubarraySumCircular(self, nums):
        hi = lo = best = worst = total = nums[0]
        for i in range(1, len(nums)):
            x = nums[i]
            total += x
            hi = x + (hi if hi > 0 else 0)
            lo = x + (lo if lo < 0 else 0)
            if hi > best:
                best = hi
            if lo < worst:
                worst = lo
        return best if best < 0 else max(best, total - worst)
