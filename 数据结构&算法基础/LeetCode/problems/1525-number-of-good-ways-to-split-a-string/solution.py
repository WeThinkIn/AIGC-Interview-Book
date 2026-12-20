class Solution:
    def numSplits(self, s):
        first = {}
        last = {}
        for i, c in enumerate(s):
            if c not in first:
                first[c] = i
            last[c] = i
        events = sorted([*first.values(), *last.values()])
        k = len(first)
        return events[k] - events[k - 1]
