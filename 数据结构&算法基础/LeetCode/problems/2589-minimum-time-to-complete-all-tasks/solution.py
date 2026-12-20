from bisect import bisect_left
from operator import itemgetter


class Solution:
    def findMinimumTime(self, tasks):
        tasks.sort(key=itemgetter(1))
        runs = [(-2, -2, 0)]
        for s, e, need in tasks:
            i = bisect_left(runs, (s,)) - 1
            _, r, pref = runs[i]
            need -= runs[-1][2] - pref + max(0, r - s + 1)
            if need <= 0:
                continue
            while e - runs[-1][1] <= need:
                l, r, _ = runs.pop()
                need += r - l + 1
            runs.append((e - need + 1, e, runs[-1][2] + need))
        return runs[-1][2]
