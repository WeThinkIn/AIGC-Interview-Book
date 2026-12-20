from bisect import bisect_left


class Solution:
    def findRightInterval(self, intervals):
        ids = {a: i for i, (a, b) in enumerate(intervals)}
        starts = sorted(ids)
        ans = []
        for a, b in intervals:
            i = bisect_left(starts, b)
            ans.append(ids[starts[i]] if i < len(starts) else -1)
        return ans
