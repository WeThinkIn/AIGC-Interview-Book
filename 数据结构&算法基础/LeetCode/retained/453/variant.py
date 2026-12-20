class Solution:
    def minMoves(self, nums):
        base = nums[0]
        ans = 0
        for i, x in enumerate(nums):
            if x < base:
                ans += (base - x) * i
                base = x
            else:
                ans += x - base
        return ans
