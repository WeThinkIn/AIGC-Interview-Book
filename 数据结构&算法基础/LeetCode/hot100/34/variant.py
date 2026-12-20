class Solution:
    def searchRange(self, nums, target):
        lo, hi = 0, len(nums) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if nums[mid] < target:
                lo = mid + 1
            elif nums[mid] > target:
                hi = mid - 1
            else:
                left = right = mid
                while lo < left:
                    i = (lo + left) // 2
                    if nums[i] == target:
                        left = i
                    else:
                        lo = i + 1
                while right < hi:
                    i = (right + hi + 1) // 2
                    if nums[i] == target:
                        right = i
                    else:
                        hi = i - 1
                return [left, right]
        return [-1, -1]
