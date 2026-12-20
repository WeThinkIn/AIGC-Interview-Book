from math import isqrt


class Solution:
    def kthFactor(self, n, k):
        last = isqrt(n)
        for i in range(1, last + 1):
            if n % i == 0:
                k -= 1
                if k == 0:
                    return i
        if last * last == n:
            last -= 1
        for i in range(last, 0, -1):
            if n % i == 0:
                k -= 1
                if k == 0:
                    return n // i
        return -1
