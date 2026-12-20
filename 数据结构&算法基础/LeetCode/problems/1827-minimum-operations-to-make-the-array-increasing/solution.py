class Solution:
    def minOperations(self, nums):
        last = ans = 0
        for x in nums:
            last = max(x, last + 1)
            ans += last - x
        return ans
