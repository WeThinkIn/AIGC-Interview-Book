from math import isqrt


class Solution:
    def countPrimes(self, n):
        if n <= 2:
            return 0
        size = n // 2
        sieve = bytearray([1]) * size
        sieve[0] = 0
        for p in range(3, isqrt(n - 1) + 1, 2):
            if sieve[p >> 1]:
                start = p * p >> 1
                sieve[start::p] = bytes((size - 1 - start) // p + 1)
        return 1 + sieve.count(1)
