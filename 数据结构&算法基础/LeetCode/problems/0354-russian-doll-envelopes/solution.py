from bisect import bisect_left


class Solution:
    def maxEnvelopes(self, envelopes):
        envelopes.sort(key=lambda p: (p[0], -p[1]))
        tails = []
        for w, h in envelopes:
            i = bisect_left(tails, h)
            if i == len(tails):
                tails.append(h)
            else:
                tails[i] = h
        return len(tails)
