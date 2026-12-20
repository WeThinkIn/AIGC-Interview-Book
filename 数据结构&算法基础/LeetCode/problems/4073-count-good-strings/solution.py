class Solution:
    def countGoodStrings(self, n):
        mod = 1_000_000_007
        a, b = 0, 1
        for i in range(n.bit_length() - 1, -1, -1):
            even = a * (2 * b - a) % mod
            odd = (a * a + b * b) % mod
            if n >> i & 1:
                a, b = odd, (even + odd) % mod
            else:
                a, b = even, odd
        return 2 * a % mod
