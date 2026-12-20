from math import isqrt


class Solution:
    def memLeak(self, memory1, memory2):
        a, b = memory1, memory2
        d = abs(a - b)
        k = (isqrt(1 + 8 * d) - 1) // 2
        if a >= b:
            a -= k * (k + 1) // 2
        else:
            b -= k * (k + 1) // 2
        if b > a:
            a, b = b, a
            flipped = True
        else:
            flipped = False

        def terms(amount, start):
            v = (isqrt((start - 1) ** 2 + 4 * amount) - (start - 1)) // 2
            return v

        p = terms(a, k + 1)
        q = terms(b, k + 2)
        p = min(p, q + 1)
        q = min(p, q)
        a -= p * (k + p)
        b -= q * (k + 1 + q)
        return [k + p + q + 1, b, a] if flipped else [k + p + q + 1, a, b]
