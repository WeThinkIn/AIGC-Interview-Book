from bisect import bisect_right
from itertools import accumulate


class Solution:
    def answerQueries(self, nums, queries):
        prefix = list(accumulate(sorted(nums)))
        return [bisect_right(prefix, x) for x in queries]
