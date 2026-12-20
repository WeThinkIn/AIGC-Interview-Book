from bisect import bisect_left


class Solution:
    def maxTwoEvents(self, events):
        ends = []
        scores = [0]
        ans = 0
        for l, r, x in sorted(events, key=lambda e: e[1]):
            ans = max(ans, x + scores[bisect_left(ends, l)])
            if x > scores[-1]:
                scores.append(x)
                ends.append(r)
        return ans
