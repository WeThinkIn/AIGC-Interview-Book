class Solution:
    def bitwiseComplement(self, n):
        return n ^ ((1 << max(n.bit_length(), 1)) - 1)
