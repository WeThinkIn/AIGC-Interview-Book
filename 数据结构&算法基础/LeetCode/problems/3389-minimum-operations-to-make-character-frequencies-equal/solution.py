from collections import Counter


class Solution:
    def makeStringGood(self, s):
        freq = Counter(s)
        values = [freq[chr(97 + i)] for i in range(26)]
        best = len(s)
        for goal in range(1, max(values) + 1):
            prev = 0
            a = b = 0
            for x in values:
                cur = b + min(x, abs(x - goal))
                if x < goal and prev:
                    extra = prev - goal if prev >= goal else prev
                    cur = min(cur, a + max(extra, goal - x))
                a, b = b, cur
                prev = x
            best = min(best, b)
        return best
