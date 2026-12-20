from math import isqrt


class Solution:
    def maxPrimes(self, n, s):
        n = min(n, s)
        prime = bytearray([1]) * (n + 1)
        for p in range(2, isqrt(n) + 1):
            if prime[p]:
                prime[p * p :: p] = bytes((n - p * p) // p + 1)
        out = []
        for p in range(2, n + 1):
            if prime[p]:
                if p > s:
                    break
                out.append(p)
                s -= p
        return out
