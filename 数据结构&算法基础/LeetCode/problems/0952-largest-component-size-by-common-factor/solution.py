from math import isqrt


class Solution:
    def largestComponentSize(self, nums):
        parent = list(range(len(nums)))
        size = [1] * len(nums)

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def link(i, j):
            i, j = root(i), root(j)
            if i == j:
                return
            if size[i] < size[j]:
                i, j = j, i
            parent[j] = i
            size[i] += size[j]

        limit = isqrt(max(nums))
        prime = bytearray([1]) * (limit + 1)
        primes = []
        for p in range(2, limit + 1):
            if prime[p]:
                primes.append(p)
                for j in range(p * p, limit + 1, p):
                    prime[j] = 0
        owner = {}
        for i, x in enumerate(nums):
            for p in primes:
                if p * p > x:
                    break
                if x % p == 0:
                    if p in owner:
                        link(i, owner[p])
                    else:
                        owner[p] = i
                    while x % p == 0:
                        x //= p
            if x > 1:
                if x in owner:
                    link(i, owner[x])
                else:
                    owner[x] = i
        return max(size)
