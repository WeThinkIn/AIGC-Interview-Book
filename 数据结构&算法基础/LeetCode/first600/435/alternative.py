from operator import itemgetter


class Solution:
    def eraseOverlapIntervals(self, intervals):
        intervals.sort(key=itemgetter(1))
        end = intervals[0][1]
        kept = 1
        for i in range(1, len(intervals)):
            a, b = intervals[i]
            if a >= end:
                kept += 1
                end = b
        return len(intervals) - kept
