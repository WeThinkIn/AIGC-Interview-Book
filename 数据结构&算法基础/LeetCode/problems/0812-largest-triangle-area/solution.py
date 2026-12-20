from itertools import combinations


class Solution:
    def largestTriangleArea(self, points):
        best = 0
        for (x, y), (a, b), (u, v) in combinations(points, 3):
            area = abs((a - x) * (v - y) - (b - y) * (u - x))
            if area > best:
                best = area
        return best / 2
