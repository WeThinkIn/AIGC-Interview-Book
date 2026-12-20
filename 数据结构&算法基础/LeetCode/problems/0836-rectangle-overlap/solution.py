class Solution:
    def isRectangleOverlap(self, rec1, rec2):
        a, b, c, d = rec1
        x, y, u, v = rec2
        return max(a, x) < min(c, u) and max(b, y) < min(d, v)
