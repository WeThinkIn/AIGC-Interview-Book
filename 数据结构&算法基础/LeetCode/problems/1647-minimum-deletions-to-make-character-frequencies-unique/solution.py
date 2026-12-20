from collections import Counter


class Solution:
    def minDeletions(self, s):
        counts = sorted(Counter(s).values(), reverse=True)
        cap = len(s)
        removed = 0
        for f in counts:
            keep = min(f, cap)
            removed += f - keep
            cap = max(0, keep - 1)
        return removed
