class Solution:
    def predictTheWinner(self, nums):
        dp = nums[:]
        for left in range(len(nums) - 2, -1, -1):
            dp[left] = nums[left]
            for right in range(left + 1, len(nums)):
                dp[right] = max(nums[left] - dp[right], nums[right] - dp[right - 1])
        return dp[-1] >= 0
