class Solution:
    def minimumOneBitOperations(self, n):
        rank = 0
        while n:
            rank ^= n
            n >>= 1
        return rank
