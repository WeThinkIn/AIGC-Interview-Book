class Solution:
    def countPartitions(self, nums, k):
        if sum(nums) < 2 * k:
            return 0
        mod = 1000000007
        dp = [0] * k
        dp[0] = 1
        for x in nums:
            for j in range(k - 1, x - 1, -1):
                dp[j] = (dp[j] + dp[j - x]) % mod
        return (pow(2, len(nums), mod) - 2 * sum(dp)) % mod
