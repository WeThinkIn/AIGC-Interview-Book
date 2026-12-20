from collections import Counter


class Solution:
    def findLHS(self, nums):
        counts = Counter(nums)
        return max(
            (size + counts[x + 1] for x, size in counts.items() if x + 1 in counts),
            default=0,
        )
