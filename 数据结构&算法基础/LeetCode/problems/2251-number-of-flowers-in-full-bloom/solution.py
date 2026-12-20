from bisect import bisect_left, bisect_right


class Solution:
    def fullBloomFlowers(self, flowers, people):
        starts = sorted(x for x, y in flowers)
        ends = sorted(y for x, y in flowers)
        return [bisect_right(starts, t) - bisect_left(ends, t) for t in people]
