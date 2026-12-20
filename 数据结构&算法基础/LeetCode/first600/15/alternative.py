from collections import Counter
from bisect import bisect_right


class Solution:
    def threeSum(self, nums):
        freq = Counter(nums)
        out = []
        if freq[0] >= 3:
            out.append([0, 0, 0])
        positive = sorted(x for x in freq if x > 0)
        negative = sorted(-x for x in freq if x < 0)
        if not negative or not positive:
            return out
        if 0 in freq:
            out.extend([-x, 0, x] for x in positive if -x in freq)
        for side, other, sign in ((positive, negative, 1), (negative, positive, -1)):
            sums = set(other)
            limit = other[-1]
            for i, x in enumerate(side):
                if x + x > limit:
                    break
                if freq[sign * x] >= 2 and x + x in sums:
                    out.append([sign * x, sign * x, -sign * (x + x)])
                stop = bisect_right(side, limit - x, i + 1)
                for y in side[i + 1 : stop]:
                    if x + y in sums:
                        out.append([sign * x, sign * y, -sign * (x + y)])
        return out
