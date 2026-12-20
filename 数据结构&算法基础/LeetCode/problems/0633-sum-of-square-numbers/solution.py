class Solution:
    def judgeSquareSum(self, c):
        if c == 0:
            return True
        while c % 2 == 0:
            c //= 2
        p = 3
        while p * p <= c:
            odd = False
            while c % p == 0:
                c //= p
                odd = not odd
            if odd and p % 4 == 3:
                return False
            p += 2
        return c % 4 != 3
