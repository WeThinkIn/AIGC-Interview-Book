class Solution:
    def minPairSum(self, nums):
        a = sorted(nums)
        return max(a[i] + a[-i - 1] for i in range(len(a) // 2))
