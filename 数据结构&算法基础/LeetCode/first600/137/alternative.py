class Solution:
    def singleNumber(self, nums):
        low = high = 0
        for x in nums:
            high |= low & x
            low ^= x
            erase = ~(low & high)
            low &= erase
            high &= erase
        return low
