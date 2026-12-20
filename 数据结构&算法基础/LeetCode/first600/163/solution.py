class Solution:
    def findMissingRanges(self, nums, lower, upper):
        ans = []
        p = lower
        for x in nums:
            if p < x:
                ans.append([p, x - 1])
            p = x + 1
        if p <= upper:
            ans.append([p, upper])
        return ans
