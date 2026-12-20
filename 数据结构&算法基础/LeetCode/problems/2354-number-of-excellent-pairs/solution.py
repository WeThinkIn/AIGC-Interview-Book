from collections import Counter


class Solution:
    def countExcellentPairs(self, nums, k):
        counts = Counter(x.bit_count() for x in set(nums))
        return sum(
            a * b for i, a in counts.items() for j, b in counts.items() if i + j >= k
        )
