from collections import Counter


class Solution:
    def minCost(self, basket1, basket2):
        diff = Counter(basket1)
        diff.subtract(basket2)
        limit = 2 * min(diff)
        odd = []
        for x, d in diff.items():
            if d % 2:
                return -1
            odd.extend([min(x, limit)] * (abs(d) // 2))
        odd.sort()
        return sum(odd[: len(odd) // 2])
