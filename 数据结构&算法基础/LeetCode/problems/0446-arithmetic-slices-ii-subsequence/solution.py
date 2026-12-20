class Solution:
    def numberOfArithmeticSlices(self, nums):
        dp = [{} for _ in nums]
        total = 0
        for i, x in enumerate(nums):
            row = dp[i]
            for j in range(i):
                d = x - nums[j]
                extend = dp[j].get(d, 0)
                total += extend
                row[d] = row.get(d, 0) + extend + 1
        return total
