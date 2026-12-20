from bisect import bisect_left, insort
from itertools import accumulate


class Solution:
    def maxSumSubmatrix(self, matrix, k):
        rows = matrix if len(matrix) <= len(matrix[0]) else list(zip(*matrix))
        w = len(rows[0])
        best = float("-inf")
        for i in range(len(rows)):
            sums = [0] * w
            for j in range(i, len(rows)):
                sums = [a + b for a, b in zip(sums, rows[j])]
                cur = peak = sums[0]
                for x in sums[1:]:
                    cur = x + cur if cur > 0 else x
                    if cur > peak:
                        peak = cur
                if peak <= best:
                    continue
                if peak <= k:
                    best = peak
                else:
                    order = [0]
                    for total in accumulate(sums):
                        p = bisect_left(order, total - k)
                        if p < len(order) and total - order[p] > best:
                            best = total - order[p]
                            if best == k:
                                return k
                        insort(order, total)
                if best == k:
                    return k
        return best
