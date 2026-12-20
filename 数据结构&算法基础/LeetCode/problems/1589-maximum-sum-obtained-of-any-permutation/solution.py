from itertools import accumulate


class Solution:
    def maxSumRangeQuery(self, nums, requests):
        diff = [0] * (len(nums) + 1)
        for l, r in requests:
            diff[l] += 1
            diff[r + 1] -= 1
        freq = sorted(accumulate(diff[:-1]))
        return sum(x * y for x, y in zip(sorted(nums), freq)) % 1000000007
