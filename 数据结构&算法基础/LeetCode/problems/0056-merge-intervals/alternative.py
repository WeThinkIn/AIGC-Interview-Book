from operator import itemgetter


class Solution:
    def merge(self, intervals):
        intervals.sort(key=itemgetter(0))
        last = intervals[0]
        result = [last]
        for seg in intervals:
            if seg[0] > last[1]:
                last = seg
                result.append(last)
            elif seg[1] > last[1]:
                last[1] = seg[1]
        return result
