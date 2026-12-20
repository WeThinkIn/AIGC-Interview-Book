class Solution:
    def sortTransformedArray(self, nums, a, b, c):
        def f(x):
            return (a * x + b) * x + c

        i, j = 0, len(nums) - 1
        ans = [0] * len(nums)
        for p in range(j, -1, -1) if a >= 0 else range(j + 1):
            x, y = f(nums[i]), f(nums[j])
            if (x >= y) == (a >= 0):
                ans[p] = x
                i += 1
            else:
                ans[p] = y
                j -= 1
        return ans
