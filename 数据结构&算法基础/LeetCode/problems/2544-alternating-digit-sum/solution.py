class Solution:
    def alternateDigitSum(self, n):
        v = 0
        while n:
            n, d = divmod(n, 10)
            v = d - v
        return v
