class Solution:
    def sortColors(self, nums):
        lo = i = 0
        hi = len(nums) - 1
        while i <= hi:
            if nums[i] == 2:
                nums[i], nums[hi] = nums[hi], nums[i]
                hi -= 1
            else:
                if nums[i] == 0:
                    nums[lo], nums[i] = nums[i], nums[lo]
                    lo += 1
                i += 1
