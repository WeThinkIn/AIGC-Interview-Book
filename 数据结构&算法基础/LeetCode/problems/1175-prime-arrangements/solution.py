from math import factorial


class Solution:
    def numPrimeArrangements(self, n):
        prime = [True] * (n + 1)
        prime[0] = prime[1] = False
        p = 2
        while p * p <= n:
            if prime[p]:
                for j in range(p * p, n + 1, p):
                    prime[j] = False
            p += 1
        k = sum(prime)
        return factorial(k) * factorial(n - k) % 1000000007
