from bisect import bisect_left
from itertools import accumulate


class Solution:
    def getTriggerTime(self, increase, requirements):
        c, r, h = [list(accumulate(values, initial=0)) for values in zip(*increase)]
        n = len(increase)
        answer = []
        for x, y, z in requirements:
            day = max(bisect_left(c, x), bisect_left(r, y), bisect_left(h, z))
            answer.append(day if day <= n else -1)
        return answer
