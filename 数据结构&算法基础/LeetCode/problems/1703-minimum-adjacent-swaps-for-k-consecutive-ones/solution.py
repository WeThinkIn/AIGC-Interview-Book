from itertools import accumulate


class Solution:
    def minMoves(self, nums, k):
        pos = []
        for i, v in enumerate(nums):
            if v:
                pos.append(i - len(pos))
        p = list(accumulate(pos, initial=0))
        best = float("inf")
        for l in range(len(pos) - k + 1):
            mid = l + k // 2
            r = l + k
            x = pos[mid]
            cost = (mid - l) * x - p[mid] + p[l] + p[r] - p[mid] - (r - mid) * x
            if cost < best:
                best = cost
        return best
