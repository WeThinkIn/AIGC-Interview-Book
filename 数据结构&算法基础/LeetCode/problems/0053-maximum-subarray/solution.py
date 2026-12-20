class Solution:
    def maxSubArray(self, nums: list[int]) -> int:
        best = nums[0]
        total = 0
        for value in nums:
            total = value if total <= 0 else total + value
            if total > best:
                best = total
        return best
