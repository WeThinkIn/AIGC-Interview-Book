from math import isqrt


class Solution:
    def gcdSort(self, nums):
        u = max(nums)
        spf = list(range(u + 1))
        for p in range(2, isqrt(u) + 1):
            if spf[p] == p:
                for x in range(p * p, u + 1, p):
                    if spf[x] == x:
                        spf[x] = p
        parent = list(range(u + 1))

        def root(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for x in set(nums):
            v = x
            while v > 1:
                p = spf[v]
                parent[root(p)] = root(x)
                while v % p == 0:
                    v //= p
        return all(x == y or root(x) == root(y) for x, y in zip(nums, sorted(nums)))
