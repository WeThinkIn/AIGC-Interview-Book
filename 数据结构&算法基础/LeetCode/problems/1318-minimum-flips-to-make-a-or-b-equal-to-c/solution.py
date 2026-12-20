class Solution:
    def minFlips(self, a, b, c):
        return ((a | b) ^ c).bit_count() + (a & b & ~c).bit_count()
