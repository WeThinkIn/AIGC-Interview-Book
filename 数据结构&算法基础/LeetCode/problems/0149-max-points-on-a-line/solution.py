from math import gcd


class Solution:
    def maxPoints(self, points):
        best = 1
        for i, (x, y) in enumerate(points):
            if len(points) - i <= best:
                break
            count = {}
            for j in range(i + 1, len(points)):
                u, v = points[j]
                a, b = u - x, v - y
                d = gcd(a, b)
                if a < 0 or (a == 0 and b < 0):
                    d = -d
                slope = (a // d, b // d)
                count[slope] = count.get(slope, 1) + 1
                if count[slope] > best:
                    best = count[slope]
        return best
