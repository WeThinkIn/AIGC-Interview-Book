class Solution:
    def rangeBitwiseAnd(self, left, right):
        bits = (left ^ right).bit_length()
        return (left >> bits) << bits
