from itertools import accumulate


class Solution:
    def maxPower(self, stations, r, k):
        n = len(stations)
        prefix = list(accumulate(stations, initial=0))
        power = [prefix[min(n, i + r + 1)] - prefix[max(0, i - r)] for i in range(n)]

        def feasible(goal):
            expire = [0] * n
            added = used = 0
            for i, x in enumerate(power):
                added -= expire[i]
                deficit = goal - x - added
                if deficit > 0:
                    used += deficit
                    if used > k:
                        return False
                    added += deficit
                    end = i + 2 * r + 1
                    if end < n:
                        expire[end] += deficit
            return True

        lo = min(power)
        hi = lo + k
        while lo < hi:
            middle = (lo + hi + 1) // 2
            if feasible(middle):
                lo = middle
            else:
                hi = middle - 1
        return lo
