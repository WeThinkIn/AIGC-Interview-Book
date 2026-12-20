class Solution:
    def minimumDifference(self, nums, k):
        a = sorted(nums)
        return min(a[i + k - 1] - a[i] for i in range(len(a) - k + 1))
