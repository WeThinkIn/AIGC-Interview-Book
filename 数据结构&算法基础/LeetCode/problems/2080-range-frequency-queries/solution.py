from bisect import bisect_left, bisect_right
from collections import defaultdict


class RangeFreqQuery:
    def __init__(self, arr):
        self.where = defaultdict(list)
        for i, x in enumerate(arr):
            self.where[x].append(i)

    def query(self, left, right, value):
        pos = self.where.get(value, ())
        return bisect_right(pos, right) - bisect_left(pos, left)
