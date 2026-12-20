class Solution:
    def validPartition(self, nums):
        a, b, c = True, False, nums[0] == nums[1]
        for i in range(2, len(nums)):
            x, y, z = nums[i - 2], nums[i - 1], nums[i]
            valid = (b and y == z) or (a and (x == y == z or x + 2 == y + 1 == z))
            a, b, c = b, c, valid
        return c
