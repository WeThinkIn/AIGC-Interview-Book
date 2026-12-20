class Solution:
    def maxProduct(self, nums):
        high = low = 1
        best = nums[0]
        for x in nums:
            if x < 0:
                high, low = low, high
            high = max(x, x * high)
            low = min(x, x * low)
            if high > best:
                best = high
        return best
