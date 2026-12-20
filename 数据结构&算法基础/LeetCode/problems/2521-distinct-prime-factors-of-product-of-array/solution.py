class Solution:
    def distinctPrimeFactors(self, nums):
        primes = set()
        for x in set(nums):
            p = 2
            while p * p <= x:
                if x % p == 0:
                    primes.add(p)
                    while x % p == 0:
                        x //= p
                p = 3 if p == 2 else p + 2
            if x > 1:
                primes.add(x)
        return len(primes)
