class Solution:
    def findMin(self, nums):
        first = nums[0]
        if first <= nums[-1]:
            return first
        lo, hi = 1, len(nums) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if nums[mid] < first:
                hi = mid
            else:
                lo = mid + 1
        return nums[lo]
