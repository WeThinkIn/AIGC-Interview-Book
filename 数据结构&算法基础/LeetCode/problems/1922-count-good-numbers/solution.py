class Solution:
    def countGoodNumbers(self, n):
        return pow(20, n // 2, 1000000007) * (5 if n & 1 else 1) % 1000000007
