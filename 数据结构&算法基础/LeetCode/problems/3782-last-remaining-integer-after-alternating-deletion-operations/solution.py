class Solution:
    def lastInteger(self, n):
        first = 1
        gap = 1
        left = True
        while n > 1:
            if not left and n % 2 == 0:
                first += gap
            n = (n + 1) // 2
            gap *= 2
            left = not left
        return first
