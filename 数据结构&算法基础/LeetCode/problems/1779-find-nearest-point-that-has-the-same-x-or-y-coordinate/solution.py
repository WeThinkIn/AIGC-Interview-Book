class Solution:
    def nearestValidPoint(self, x, y, points):
        best = float("inf")
        idx = -1
        for i, (a, b) in enumerate(points):
            if a == x or b == y:
                d = abs(x - a) + abs(y - b)
                if d < best:
                    idx, best = i, d
        return idx
