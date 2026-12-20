class Solution:
    def pivotArray(self, nums, pivot):
        ans = [pivot] * len(nums)
        left = 0
        right = len(nums) - 1
        for x in nums:
            if x < pivot:
                ans[left] = x
                left += 1
        for x in reversed(nums):
            if x > pivot:
                ans[right] = x
                right -= 1
        return ans
