from bisect import bisect_left
from itertools import accumulate


class Solution:
    def minSubArrayLen(self, target, nums):
        prefix = list(accumulate(nums, initial=0))
        size = len(nums)
        best = size + 1
        hi = size + 1
        for i, current in enumerate(prefix):
            if current + target > prefix[-1]:
                break
            at = bisect_left(prefix, current + target, i + 1, min(hi, i + best))
            if at - i < best:
                best = at - i
            if best == 1:
                break
        return best if best <= size else 0
