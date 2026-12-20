class Solution:
    def numOfWays(self, n):
        p = 1000000007
        x = y = 6
        a, b, c, d = 3, 2, 2, 2
        n -= 1
        while n:
            if n & 1:
                x, y = (a * x + b * y) % p, (c * x + d * y) % p
            a, b, c, d = (
                (a * a + b * c) % p,
                b * (a + d) % p,
                c * (a + d) % p,
                (b * c + d * d) % p,
            )
            n >>= 1
        return (x + y) % p
