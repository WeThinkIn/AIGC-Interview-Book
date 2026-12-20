from heapq import heapify, heapreplace


class Solution:
    def nthSuperUglyNumber(self, n, primes):
        a = [1]
        q = [(p, p, 0) for p in primes]
        heapify(q)
        while len(a) < n:
            x, p, i = q[0]
            if x != a[-1]:
                a.append(x)
            heapreplace(q, (p * a[i + 1], p, i + 1))
        return a[-1]
