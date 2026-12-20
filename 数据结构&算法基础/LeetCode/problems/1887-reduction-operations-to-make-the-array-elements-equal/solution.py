from collections import Counter


class Solution:
    def reductionOperations(self, nums):
        counts = Counter(nums)
        return sum(i * counts[x] for i, x in enumerate(sorted(counts)))
