class Solution:
    def minOperations(self, nums):
        return sum(x.bit_count() for x in nums) + max(0, max(nums).bit_length() - 1)
