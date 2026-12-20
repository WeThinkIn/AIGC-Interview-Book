from collections import Counter
from math import isqrt
from functools import cache


class Solution:
    def numSquarefulPerms(self, nums):
        counts = Counter(nums)
        keys = list(counts)
        n = len(keys)
        edges = [
            [j for j, y in enumerate(keys) if isqrt(x + y) ** 2 == x + y] for x in keys
        ]
        edges.append(list(range(n)))

        @cache
        def count(prev, left):
            if not any(left):
                return 1
            ans = 0
            for i in edges[prev]:
                if left[i]:
                    new = left[:i] + (left[i] - 1,) + left[i + 1 :]
                    ans += count(i, new)
            return ans

        return count(n, tuple(counts.values()))
