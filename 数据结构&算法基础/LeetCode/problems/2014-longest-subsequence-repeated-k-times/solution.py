from collections import Counter


class Solution:
    def longestSubsequenceRepeatedK(self, s, k):
        quota = {c: v // k for c, v in Counter(s).items() if v >= k}
        chars = sorted(quota, reverse=True)

        def feasible(seq):
            it = iter(s)
            return all(c in it for c in seq * k)

        level = [""]
        while True:
            nxt = []
            for p in level:
                for c in chars:
                    if p.count(c) < quota[c] and feasible(p + c):
                        nxt.append(p + c)
            if not nxt:
                return level[0]
            level = nxt
