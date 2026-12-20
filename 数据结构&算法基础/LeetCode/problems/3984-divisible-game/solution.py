from math import isqrt


class Solution:
    def divisibleGame(self, nums):
        limit = isqrt(max(nums))
        composite = bytearray(limit + 1)
        primes = []
        for p in range(2, limit + 1):
            if not composite[p]:
                primes.append(p)
                for i in range(p * p, limit + 1, p):
                    composite[i] = 1
        state = {}
        prefix = 0
        score = -1
        chosen = 2
        for x in nums:
            v = x
            factors = []
            for p in primes:
                if p * p > v:
                    break
                if v % p == 0:
                    factors.append(p)
                    while v % p == 0:
                        v //= p
            if v > 1:
                factors.append(v)
            for p in factors:
                old, end = state.get(p, (0, 0))
                value = max(0, old - (prefix - end)) + x
                state[p] = (value, prefix + x)
                if value > score or value == score and p < chosen:
                    score, chosen = value, p
            prefix += x
        return score * chosen % 1_000_000_007
