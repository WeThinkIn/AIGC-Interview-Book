class Solution:
    def search(self, nums: list[int], target: int) -> bool:
        lo, hi = 0, len(nums) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            x = nums[mid]
            if x == target:
                return True
            if nums[lo] == x == nums[hi]:
                lo += 1
                hi -= 1
            elif nums[lo] <= x:
                if nums[lo] <= target < x:
                    hi = mid - 1
                else:
                    lo = mid + 1
            elif x < target <= nums[hi]:
                lo = mid + 1
            else:
                hi = mid - 1
        return False
