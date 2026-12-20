class Solution:
    def isHappy(self, n):
        seen = set()
        squares = (0, 1, 4, 9, 16, 25, 36, 49, 64, 81)
        while n != 1 and n not in seen:
            seen.add(n)
            total = 0
            while n:
                n, d = divmod(n, 10)
                total += squares[d]
            n = total
        return n == 1
