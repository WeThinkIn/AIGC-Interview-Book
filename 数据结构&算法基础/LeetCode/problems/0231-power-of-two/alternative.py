class Solution:
    def isPowerOfTwo(self, n):
        return n > 0 and (1 << 30) % n == 0
