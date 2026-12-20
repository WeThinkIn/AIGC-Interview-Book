from bisect import bisect_left


class Solution:
    def maxValue(self, events, k):
        events = sorted(events, key=lambda e: e[1])
        ends = [e[1] for e in events]
        prev = [bisect_left(ends, s) for s, _, _ in events]
        old = [0] * (len(events) + 1)
        for _ in range(k):
            cur = [0]
            for i, (_, _, v) in enumerate(events):
                cur.append(max(cur[-1], v + old[prev[i]]))
            if old == cur:
                break
            old = cur
        return old[-1]
