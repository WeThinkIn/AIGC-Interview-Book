from collections import Counter
from functools import cache


class Solution:
    def minStickers(self, stickers, target):
        needed = Counter(target)
        letters = list(needed)
        full = tuple(needed[c] for c in letters)
        available = set()
        for w in stickers:
            counts = Counter(w)
            available.add(tuple(min(counts[c], needed[c]) for c in letters))
        available = [
            v
            for v in available
            if not any(
                v != other and all(a <= b for a, b in zip(v, other))
                for other in available
            )
        ]
        by_index = [[v for v in available if v[i]] for i in range(len(letters))]
        if not all(by_index):
            return -1
        order = sorted(range(len(letters)), key=lambda i: len(by_index[i]))

        @cache
        def solve(rem):
            for i in order:
                if rem[i]:
                    return 1 + min(
                        solve(tuple(max(a - b, 0) for a, b in zip(rem, v)))
                        for v in by_index[i]
                    )
            return 0

        return solve(full)
