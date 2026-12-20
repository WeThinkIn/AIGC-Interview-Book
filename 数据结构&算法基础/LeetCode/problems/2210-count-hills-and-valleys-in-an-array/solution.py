class Solution:
    def countHillValley(self, nums):
        prev = nums[0]
        trend = ans = 0
        for x in nums:
            if x == prev:
                continue
            if trend * (x - prev) < 0:
                ans += 1
            trend = x - prev
            prev = x
        return ans
