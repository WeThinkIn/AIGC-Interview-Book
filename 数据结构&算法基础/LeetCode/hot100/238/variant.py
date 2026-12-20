class Solution:
    def productExceptSelf(self, nums: list[int]) -> list[int]:
        n = len(nums)
        out = [1] * n
        left = right = 1
        for i, x in enumerate(nums):
            j = n - 1 - i
            out[i] *= left
            out[j] *= right
            if i != n - 1:
                left *= x
                right *= nums[j]
        return out
