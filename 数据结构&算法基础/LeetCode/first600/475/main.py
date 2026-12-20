from bisect import bisect_left


class Solution:
    def findRadius(self, houses, heaters):
        heaters.sort()
        best = 0
        for x in houses:
            i = bisect_left(heaters, x)
            left = x - heaters[i - 1] if i else float("inf")
            right = heaters[i] - x if i < len(heaters) else float("inf")
            best = max(best, min(left, right))
        return best
