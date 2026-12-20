class Solution:
    def eraseOverlapIntervals(self, intervals):
        intervals.sort(key=lambda p: p[1])
        last = float("-inf")
        removed = 0
        for l, r in intervals:
            if l < last:
                removed += 1
            else:
                last = r
        return removed
