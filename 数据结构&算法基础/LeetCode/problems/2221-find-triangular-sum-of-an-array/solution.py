class Solution:
    def triangularSum(self, nums):
        n = len(nums) - 1
        coef = 1
        total = 0
        for i, x in enumerate(nums):
            total += x * (coef % 10)
            coef = coef * (n - i) // (i + 1)
        return total % 10
