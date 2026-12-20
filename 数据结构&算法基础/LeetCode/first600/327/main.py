from itertools import accumulate
from bisect import bisect_left, bisect_right


class Solution:
    def countRangeSum(self, nums, lower, upper):
        sums = list(accumulate(nums, initial=0))
        order = sorted(set(sums))
        positions = {v: i for i, v in enumerate(order, 1)}
        bit = [0] * (len(order) + 1)

        def query(i):
            total = 0
            while i:
                total += bit[i]
                i -= i & -i
            return total

        ans = 0
        for s in sums:
            hi = bisect_right(order, s - lower)
            lo = bisect_left(order, s - upper)
            ans += query(hi) - query(lo)
            i = positions[s]
            while i < len(bit):
                bit[i] += 1
                i += i & -i
        return ans
