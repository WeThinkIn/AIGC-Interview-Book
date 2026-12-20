class Solution:
    def maxDistToClosest(self, seats):
        last = -1
        best = 0
        for i, v in enumerate(seats):
            if v:
                best = max(best, i if last < 0 else (i - last) // 2)
                last = i
        return max(best, len(seats) - 1 - last)
