from itertools import combinations
from functools import lru_cache
from collections import Counter


class Solution:
    def minimumIncompatibility(self, nums, k):
        n = len(nums)
        if max(Counter(nums).values()) > k:
            return -1
        if n == k:
            return 0
        width = n // k
        a = sorted(nums)

        @lru_cache(None)
        def solve(remaining):
            if not remaining:
                return 0
            available = {}
            for i, x in enumerate(a):
                if remaining >> i & 1:
                    available.setdefault(x, 1 << i)
            if len(available) < width:
                return 10**9
            values = list(available)
            first = values[0]
            best = 10**9
            for group in combinations(values[1:], width - 1):
                mask = available[first] + sum(available[v] for v in group)
                diff = group[-1] - first
                if diff < best:
                    best = min(best, diff + solve(remaining ^ mask))
            return best

        value = solve((1 << n) - 1)
        return value if value < 10**9 else -1
