from bisect import bisect_left
from itertools import accumulate


class Solution:
    def maxSumSubmatrix(self, matrix, k):
        rows = matrix if len(matrix) <= len(matrix[0]) else list(zip(*matrix))
        w = len(rows[0])
        best = float("-inf")
        for top in range(len(rows)):
            totals = [0] * w
            for bottom in range(top, len(rows)):
                totals = [a + b for a, b in zip(totals, rows[bottom])]
                sums = list(accumulate(totals, initial=0))
                order = sorted(sums)
                seen = 0
                for s in sums:
                    j = bisect_left(order, s - k)
                    avail = seen >> j
                    if avail:
                        v = s - order[j + (avail & -avail).bit_length() - 1]
                        if v == k:
                            return k
                        if v > best:
                            best = v
                    seen |= 1 << bisect_left(order, s)
        return best
