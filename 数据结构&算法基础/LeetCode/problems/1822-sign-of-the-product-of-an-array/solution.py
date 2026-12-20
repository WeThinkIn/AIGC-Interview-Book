class Solution:
    def arraySign(self, nums):
        ans = 1
        for x in nums:
            if not x:
                return 0
            if x < 0:
                ans = -ans
        return ans
