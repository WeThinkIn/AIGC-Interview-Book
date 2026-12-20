class Solution:
    def maximumScore(self, a, b, c):
        s = a + b + c
        return min(s // 2, s - max(a, b, c))
