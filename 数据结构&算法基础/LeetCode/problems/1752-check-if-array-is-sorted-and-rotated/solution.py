class Solution:
    def check(self, nums):
        falls = 0
        for i, x in enumerate(nums):
            if nums[i - 1] > x:
                falls += 1
                if falls > 1:
                    return False
        return True
