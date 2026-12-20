from collections import Counter
from functools import lru_cache


class Solution:
    def canDistribute(self, nums, quantity):
        demand = sorted(quantity, reverse=True)
        m = len(demand)
        values = tuple(sorted(Counter(nums).values(), reverse=True)[:m])

        @lru_cache(None)
        def fit(i, bags):
            if i == m:
                return True
            k = demand[i]
            for j, v in enumerate(bags):
                if v < k:
                    break
                if j and v == bags[j - 1]:
                    continue
                left = bags[:j] + bags[j + 1 :] + (v - k,)
                if fit(i + 1, tuple(sorted(left, reverse=True))):
                    return True
                if v == k:
                    break
            return False

        return fit(0, values)
