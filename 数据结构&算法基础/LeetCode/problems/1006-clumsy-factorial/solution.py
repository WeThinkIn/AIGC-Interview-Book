class Solution:
    def clumsy(self, n):
        if n <= 4:
            return (0, 1, 2, 6, 7)[n]
        return n + (1, 2, 2, -1)[n % 4]
