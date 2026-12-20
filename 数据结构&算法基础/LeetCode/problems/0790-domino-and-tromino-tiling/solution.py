class Solution:
    def numTilings(self, n):
        if n <= 2:
            return n
        a, b, c = 1, 1, 2
        for _ in range(3, n + 1):
            a, b, c = b, c, (2 * c + a) % 1000000007
        return c
