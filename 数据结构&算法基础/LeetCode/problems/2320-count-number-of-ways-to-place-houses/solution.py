class Solution:
    def countHousePlacements(self, n):
        mod = 1000000007
        a, b = 0, 1
        for bit in bin(n + 2)[2:]:
            c = a * (2 * b - a) % mod
            d = (a * a + b * b) % mod
            if bit == "0":
                a, b = c, d
            else:
                a, b = d, (c + d) % mod
        return a * a % mod
