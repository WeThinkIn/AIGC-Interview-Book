class Solution:
    def nthSuperUglyNumber(self, n, primes):
        ugly = [1] * n
        ptr = [0] * len(primes)
        values = primes[:]
        for i in range(1, n):
            x = min(values)
            ugly[i] = x
            for j, y in enumerate(values):
                if y == x:
                    ptr[j] += 1
                    values[j] = primes[j] * ugly[ptr[j]]
        return ugly[-1]
