class Solution:
    def countSpecialSubsequences(self, nums):
        dp = [0, 0, 0]
        for x in nums:
            dp[x] = (2 * dp[x] + (dp[x - 1] if x else 1)) % 1000000007
        return dp[2]
