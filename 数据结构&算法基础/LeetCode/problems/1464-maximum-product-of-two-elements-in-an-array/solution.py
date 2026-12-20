class Solution:
    def maxProduct(self, nums):
        x = y = 0
        for v in nums:
            if v >= x:
                y, x = x, v
            elif v > y:
                y = v
        return (x - 1) * (y - 1)
