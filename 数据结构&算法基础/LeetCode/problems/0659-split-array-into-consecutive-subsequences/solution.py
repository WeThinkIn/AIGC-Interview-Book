from itertools import groupby


class Solution:
    def isPossible(self, nums):
        one = two = long = 0
        prev = None
        for x, run in groupby(nums):
            count = sum(1 for _ in run)
            if prev is None or x != prev + 1:
                if one or two:
                    return False
                long = 0
            if count < one + two:
                return False
            extend = min(long, count - one - two)
            one, two, long = count - one - two - extend, one, two + extend
            prev = x
        return not one and not two
