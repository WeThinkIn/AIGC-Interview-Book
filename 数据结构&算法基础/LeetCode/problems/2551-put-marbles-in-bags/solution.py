from itertools import pairwise


class Solution:
    def putMarbles(self, weights, k):
        if k == 1 or k == len(weights):
            return 0
        cuts = sorted(x + y for x, y in pairwise(weights))
        return sum(cuts[1 - k :]) - sum(cuts[: k - 1])
