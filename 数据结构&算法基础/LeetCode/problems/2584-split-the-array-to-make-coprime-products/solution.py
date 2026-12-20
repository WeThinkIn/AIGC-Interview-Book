from math import isqrt


class Solution:
    def findValidSplit(self, nums):
        n = len(nums)
        if n < 2:
            return -1
        u = isqrt(max(nums))
        isprime = bytearray([1]) * (u + 1)
        primes = []
        for p in range(2, u + 1):
            if isprime[p]:
                primes.append(p)
                if p * p <= u:
                    isprime[p * p :: p] = bytes((u - p * p) // p + 1)
        first = {}
        right = list(range(n))
        for i, x in enumerate(nums):
            for p in primes:
                if p * p > x:
                    break
                if x % p:
                    continue
                right[first.setdefault(p, i)] = i
                while x % p == 0:
                    x //= p
            if x > 1:
                right[first.setdefault(x, i)] = i
        end = 0
        for i in range(n - 1):
            end = max(end, right[i])
            if end == i:
                return i
        return -1
