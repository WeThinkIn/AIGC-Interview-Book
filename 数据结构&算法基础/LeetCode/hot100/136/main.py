class Solution:
    def singleNumber(self, nums):
        unique = 0
        for x in nums:
            unique ^= x
        return unique
