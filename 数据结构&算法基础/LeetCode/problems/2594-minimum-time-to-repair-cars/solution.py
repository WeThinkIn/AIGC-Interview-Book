from collections import Counter
from math import isqrt


class Solution:
    def repairCars(self, ranks, cars):
        freq = Counter(ranks)
        lo, hi = 0, min(freq) * cars * cars
        while lo < hi:
            mid = (lo + hi) // 2
            done = 0
            for rank, cnt in freq.items():
                done += cnt * isqrt(mid // rank)
                if done >= cars:
                    break
            if done >= cars:
                hi = mid
            else:
                lo = mid + 1
        return lo
