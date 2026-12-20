from collections import defaultdict
from math import comb


class Solution:
    def getProbability(self, balls):
        half = sum(balls) // 2
        dp = {(0, 0): 1}
        for n in balls:
            take = [(i, (i > 0) - (i < n), comb(n, i)) for i in range(n + 1)]
            new = defaultdict(int)
            for (k, d), ways in dp.items():
                for i, delta, c in take:
                    if k + i <= half:
                        new[k + i, d + delta] += ways * c
            dp = new
        return dp[half, 0] / comb(2 * half, half)
