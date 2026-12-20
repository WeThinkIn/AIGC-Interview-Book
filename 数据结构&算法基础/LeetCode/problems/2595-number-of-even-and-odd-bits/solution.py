class Solution:
    def evenOddBit(self, n):
        even = (n & 0x5555).bit_count()
        return [even, n.bit_count() - even]
