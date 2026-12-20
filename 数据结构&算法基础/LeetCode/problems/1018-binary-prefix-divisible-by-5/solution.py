class Solution:
    def prefixesDivBy5(self, nums):
        r = 0
        ans = []
        for bit in nums:
            r = (r * 2 + bit) % 5
            ans.append(r == 0)
        return ans
