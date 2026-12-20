from math import isqrt


class Solution:
    def primePalindrome(self, n):
        for p in (2, 3, 5, 7, 11):
            if p >= n:
                return p

        def prime(x):
            if x % 2 == 0 or x % 3 == 0:
                return False
            for a in range(5, isqrt(x) + 1, 6):
                if x % a == 0 or x % (a + 2) == 0:
                    return False
            return True

        size = len(str(n))
        half = 10 ** (size // 2) if size % 2 == 0 else int(str(n)[: size // 2 + 1])
        while True:
            s = str(half)
            x = int(s + s[-2::-1])
            if x >= n and prime(x):
                return x
            half += 1
