class Solution:
    def maxProduct(self, nums):
        best = nums[0]
        left = right = 1
        for a, b in zip(nums, reversed(nums)):
            left = (left or 1) * a
            right = (right or 1) * b
            if left > best:
                best = left
            if right > best:
                best = right
        return best
