from collections import Counter


class Solution:
    def minSteps(self, s, t):
        diff = Counter(s)
        diff.subtract(t)
        return sum(map(abs, diff.values()))
