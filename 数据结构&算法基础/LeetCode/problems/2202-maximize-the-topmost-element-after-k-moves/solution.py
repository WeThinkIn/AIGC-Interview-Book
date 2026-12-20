class Solution:
    def maximumTop(self, nums, k):
        n = len(nums)
        if k == 0:
            return nums[0]
        if n == 1:
            return -1 if k % 2 else nums[0]
        if k > n:
            return max(nums)
        best = nums[k] if k < n else -1
        for i in range(k - 1):
            if nums[i] > best:
                best = nums[i]
        return best
