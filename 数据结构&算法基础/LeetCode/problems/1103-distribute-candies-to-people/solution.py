from math import isqrt


class Solution:
    def distributeCandies(self, candies, num_people):
        n = num_people
        t = (isqrt(8 * candies + 1) - 1) // 2
        cycles, r = divmod(t, n)
        base = n * cycles * (cycles - 1) // 2
        out = [cycles * (i + 1) + base for i in range(n)]
        for i in range(r):
            out[i] += cycles * n + i + 1
        out[r] += candies - t * (t + 1) // 2
        return out
