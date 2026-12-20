from functools import lru_cache


class Solution:
    def maxHappyGroups(self, batchSize, groups):
        freq = [0] * batchSize
        for g in groups:
            freq[g % batchSize] += 1
        ans = freq[0]
        for i in range(1, batchSize // 2 + 1):
            j = batchSize - i
            pairs = freq[i] // 2 if i == j else min(freq[i], freq[j])
            ans += pairs
            freq[i] -= pairs
            freq[j] -= pairs
        rest = [i for i in range(1, batchSize) if freq[i]]

        @lru_cache(None)
        def solve(state):
            total = sum(c * i for c, i in zip(state, rest))
            if not total:
                return 0
            best = 0
            for j, c in enumerate(state):
                if c:
                    prev = state[:j] + (c - 1,) + state[j + 1 :]
                    best = max(best, solve(prev) + ((total - rest[j]) % batchSize == 0))
            return best

        return ans + solve(tuple(freq[i] for i in rest))
