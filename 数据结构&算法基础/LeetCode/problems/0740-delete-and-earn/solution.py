from collections import Counter


class Solution:
    def deleteAndEarn(self, nums):
        freq = Counter(nums)
        skip = take = 0
        last = -1
        for x in sorted(freq):
            best = max(skip, take)
            take = x * freq[x] + (skip if x == last + 1 else best)
            skip = best
            last = x
        return max(skip, take)
