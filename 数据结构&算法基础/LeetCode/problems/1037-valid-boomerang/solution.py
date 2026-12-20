class Solution:
    def isBoomerang(self, points):
        (x, y), (u, v), (p, q) = points
        return (u - x) * (q - y) != (v - y) * (p - x)
