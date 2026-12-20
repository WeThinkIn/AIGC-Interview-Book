class Solution:
    def minEatingSpeed(self, piles, h):
        lo = (sum(piles) + h - 1) // h
        hi = max(piles)
        while lo < hi:
            speed = (lo + hi) // 2
            hours = sum((x - 1) // speed + 1 for x in piles)
            if hours <= h:
                hi = speed
            else:
                lo = speed + 1
        return lo
