class Solution:
    def longestSubarray(self, nums):
        prev = cur = ans = 0
        for x in nums:
            if x:
                cur += 1
            else:
                prev, cur = cur, 0
            ans = max(ans, prev + cur)
        return min(ans, len(nums) - 1)
