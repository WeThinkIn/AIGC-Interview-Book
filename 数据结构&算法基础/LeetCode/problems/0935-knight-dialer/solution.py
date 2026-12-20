class Solution:
    def knightDialer(self, n):
        if n == 1:
            return 10
        mod = 1000000007
        a, b, c, d = 1, 1, 1, 1
        for _ in range(n - 1):
            a, b, c, d = (b + c) % mod, 2 * a % mod, (2 * a + d) % mod, 2 * c % mod
        return (4 * a + 2 * b + 2 * c + d) % mod
