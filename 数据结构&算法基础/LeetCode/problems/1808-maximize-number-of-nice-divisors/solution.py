class Solution:
    def maxNiceDivisors(self, primeFactors):
        if primeFactors <= 3:
            return primeFactors
        q, r = divmod(primeFactors, 3)
        if r == 1:
            q -= 1
            r = 4
        return pow(3, q, 1000000007) * (r or 1) % 1000000007
