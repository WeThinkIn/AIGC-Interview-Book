class Solution:
    def searchInsert(self, nums, target):
        left, right = 0, len(nums) - 1
        while left <= right:
            mid = (left + right) // 2
            x = nums[mid]
            if x == target:
                return mid
            if x < target:
                left = mid + 1
            else:
                right = mid - 1
        return left
