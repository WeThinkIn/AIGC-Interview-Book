from functools import lru_cache
from itertools import combinations


class Solution:
    def minNumberOfSemesters(self, n, relations, k):
        needs = [0] * n
        for a, b in relations:
            needs[b - 1] |= 1 << (a - 1)
        full = (1 << n) - 1

        @lru_cache(None)
        def solve(done):
            if done == full:
                return 0
            available = [
                1 << i
                for i, p in enumerate(needs)
                if not done >> i & 1 and p & done == p
            ]
            if len(available) <= k:
                return 1 + solve(done | sum(available))
            remain = n - done.bit_count()
            bound = (remain + k - 1) // k
            best = remain
            for chosen in combinations(available, k):
                best = min(best, 1 + solve(done | sum(chosen)))
                if best == bound:
                    break
            return best

        return solve(0)
