class Solution:
    def maxPower(self, s):
        best = length = 0
        prev = None
        for c in s:
            length = length + 1 if prev == c else 1
            best = max(best, length)
            prev = c
        return best
