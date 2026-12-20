class Solution:
    def maxNonOverlapping(self, nums, target):
        seen = {0}
        prefix = ans = 0
        for v in nums:
            prefix += v
            if prefix - target in seen:
                ans += 1
                prefix = 0
                seen = {0}
            else:
                seen.add(prefix)
        return ans
