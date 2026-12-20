class Solution:
    def maxRotateFunction(self, nums):
        n = len(nums)
        total = sum(nums)
        cur = sum(i * x for i, x in enumerate(nums))
        best = cur
        for i in range(n - 1, 0, -1):
            cur += total - n * nums[i]
            if cur > best:
                best = cur
        return best
