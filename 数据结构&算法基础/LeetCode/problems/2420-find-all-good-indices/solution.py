class Solution:
    def goodIndices(self, nums, k):
        n = len(nums)
        right = [1] * n
        for i in range(n - 2, -1, -1):
            if nums[i] <= nums[i + 1]:
                right[i] = right[i + 1] + 1
        ans = []
        length = 1
        for i in range(1, n - k):
            if i >= 2:
                length = length + 1 if nums[i - 2] >= nums[i - 1] else 1
            if length >= k and right[i + 1] >= k:
                ans.append(i)
        return ans
