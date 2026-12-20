from collections import Counter


class Solution:
    def destroyTargets(self, nums, space):
        freq = Counter(x % space for x in nums)
        top = max(freq.values())
        return min(x for x in nums if freq[x % space] == top)
