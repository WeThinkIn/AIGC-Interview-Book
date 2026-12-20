class Solution:
    def isMonotonic(self, nums):
        up = down = False
        for i in range(1, len(nums)):
            if nums[i] > nums[i - 1]:
                up = True
            elif nums[i] < nums[i - 1]:
                down = True
            if up and down:
                return False
        return True
