class Solution:
    def smallestRangeII(self, nums, k):
        nums.sort()
        lo, hi = nums[0], nums[-1]
        ans = hi - lo
        for i in range(1, len(nums)):
            a = min(lo + k, nums[i] - k)
            b = max(hi - k, nums[i - 1] + k)
            ans = min(ans, b - a)
        return ans
