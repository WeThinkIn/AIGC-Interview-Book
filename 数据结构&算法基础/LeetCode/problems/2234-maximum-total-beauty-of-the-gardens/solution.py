from bisect import bisect_left
from itertools import accumulate


class Solution:
    def maximumBeauty(self, flowers, newFlowers, target, full, partial):
        flowers.sort()
        n = len(flowers)
        m = bisect_left(flowers, target)
        prefix = list(accumulate(flowers[:m], initial=0))
        j = m
        best = 0
        for i in range(m, -1, -1):
            if newFlowers < 0:
                break
            value = (n - i) * full
            if i:
                j = min(j, i)
                while j > 1 and flowers[j - 1] * j - prefix[j] > newFlowers:
                    j -= 1
                level = min(target - 1, (prefix[j] + newFlowers) // j)
                value += level * partial
            best = max(best, value)
            if i:
                newFlowers -= target - flowers[i - 1]
        return best
