class Solution:
    def minTimeToVisitAllPoints(self, points):
        total = 0
        for i in range(1, len(points)):
            x, y = points[i - 1]
            u, v = points[i]
            total += max(abs(x - u), abs(y - v))
        return total
