class Solution:
    def minIncrementForUnique(self, nums):
        nums.sort()
        ans = need = 0
        for v in nums:
            if v < need:
                ans += need - v
            else:
                need = v
            need += 1
        return ans
