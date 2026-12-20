from bisect import bisect_left
from collections import defaultdict


class Solution:
    def findRotateSteps(self, ring, key):
        where = defaultdict(list)
        for i, c in enumerate(ring):
            where[c].append(i)
        n = len(ring)
        cost = {0: 0}
        previous = None
        for c in key:
            if c == previous:
                continue
            previous = c
            indices = where[c]
            nxt = {}
            for i, steps in cost.items():
                t = bisect_left(indices, i)
                for j in (indices[t - 1], indices[t % len(indices)]):
                    gap = abs(i - j)
                    value = steps + min(gap, n - gap)
                    if j not in nxt or value < nxt[j]:
                        nxt[j] = value
            cost = nxt
        return min(cost.values()) + len(key)
