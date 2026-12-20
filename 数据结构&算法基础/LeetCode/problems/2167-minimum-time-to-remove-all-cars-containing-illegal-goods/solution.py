class Solution:
    def minimumTime(self, s):
        left = 0
        best = len(s)
        for i, c in enumerate(s, 1):
            if c == "1":
                left = min(left + 2, i)
            best = min(best, left + len(s) - i)
        return best
