class Solution:
    def countElements(self, nums):
        lo, hi = min(nums), max(nums)
        if lo == hi:
            return 0
        return len(nums) - nums.count(lo) - nums.count(hi)
