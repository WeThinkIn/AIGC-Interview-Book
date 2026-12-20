from bisect import bisect_left, bisect_right
from operator import itemgetter


class Solution:
    def insert(self, intervals, newInterval):
        a, b = newInterval
        i = bisect_left(intervals, a, key=itemgetter(1))
        j = bisect_right(intervals, b, lo=i, key=itemgetter(0))
        if i < j:
            a = min(a, intervals[i][0])
            b = max(b, intervals[j - 1][1])
        out = intervals[:i]
        out.append([a, b])
        out.extend(intervals[j:])
        return out
