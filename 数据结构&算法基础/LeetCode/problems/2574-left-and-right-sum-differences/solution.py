class Solution:
    def leftRightDifference(self, nums):
        d = sum(nums)
        ans = []
        for x in nums:
            d -= x
            ans.append(abs(d))
            d -= x
        return ans
