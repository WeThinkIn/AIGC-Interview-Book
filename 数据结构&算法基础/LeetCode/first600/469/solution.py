class Solution:
    def isConvex(self, points):
        n = len(points)
        sign = 0
        for i, (x, y) in enumerate(points):
            a, b = points[i - 1]
            c, d = points[(i + 1) % n]
            cross = (x - a) * (d - y) - (y - b) * (c - x)
            if cross * sign < 0:
                return False
            if cross:
                sign = cross
        return True
