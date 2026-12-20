from math import isqrt


class Solution:
    def splitArray(self, nums: list[int]) -> int:
        if len(nums) == 1:
            return 1
        bound = max(nums)
        prime = [0] * (bound + 1)
        for p in range(2, isqrt(bound) + 1):
            if prime[p] == 0:
                for i in range(p * p, bound + 1, p):
                    if not prime[i]:
                        prime[i] = p
        best = {}
        count = 0
        for x in nums:
            new_count = count + 1
            while x > 1:
                p = prime[x] or x
                old = best.get(p, count)
                if count < old:
                    old = count
                best[p] = old
                new_count = min(new_count, old + 1)
                while x % p == 0:
                    x //= p
            count = new_count
        return count
