class Solution:
    def minImpossibleOR(self, nums):
        bits = 0
        for x in nums:
            if x & (x - 1) == 0:
                bits |= x
        return (bits + 1) & ~bits
