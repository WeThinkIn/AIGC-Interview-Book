class Solution:
    def getAverages(self, nums, k):
        n = len(nums)
        ans = [-1] * n
        width = 2 * k + 1
        if width > n:
            return ans
        s = 0
        for i, x in enumerate(nums):
            s += x
            if i >= width:
                s -= nums[i - width]
            if i >= width - 1:
                ans[i - k] = s // width
        return ans
