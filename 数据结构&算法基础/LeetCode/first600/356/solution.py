class Solution:
    def isReflected(self, points):
        points = set(map(tuple, points))
        twice = min(x for x, y in points) + max(x for x, y in points)
        return all((twice - x, y) in points for x, y in points)
