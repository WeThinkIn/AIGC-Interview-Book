from collections import Counter


class Solution:
    def minNumBooths(self, demand):
        need = Counter()
        for row in demand:
            need |= Counter(row)
        return sum(need.values())
