from math import factorial


class Solution:
    def abbreviateProduct(self, left, right):
        def exponent(n, p):
            hits = 0
            while n:
                n //= p
                hits += n
            return hits

        z = min(exponent(right, p) - exponent(left - 1, p) for p in (2, 5))
        x = factorial(right) // (factorial(left - 1) * 10**z)
        if x < 10**10:
            return f"{x}e{z}"
        power = (x.bit_length() - 1) * 30103 // 100000
        scale = 10 ** (power - 4)
        while x < 10000 * scale:
            scale //= 10
        while x >= 100000 * scale:
            scale *= 10
        return f"{x // scale}...{x % 100000:05d}e{z}"
