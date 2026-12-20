from collections import Counter


class Solution:
    def canReorderDoubled(self, arr):
        counts = Counter(arr)
        if counts[0] % 2:
            return False
        counts.pop(0, None)
        for x in sorted(counts, key=abs):
            k = counts[x]
            if k > counts[2 * x]:
                return False
            counts[2 * x] -= k
        return True
