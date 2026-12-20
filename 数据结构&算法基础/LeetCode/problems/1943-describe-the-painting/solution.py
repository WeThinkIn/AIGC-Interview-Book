from collections import defaultdict


class Solution:
    def splitPainting(self, segments):
        events = defaultdict(int)
        for a, b, c in segments:
            events[a] += c
            events[b] -= c
        ans = []
        prev = color = 0
        for x in sorted(events):
            if color:
                ans.append([prev, x, color])
            color += events[x]
            prev = x
        return ans
