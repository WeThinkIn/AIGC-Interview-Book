class Solution:
    def checkStraightLine(self, coordinates):
        x, y = coordinates[0]
        a, b = coordinates[1]
        dx, dy = a - x, b - y
        return all((u - x) * dy == (v - y) * dx for u, v in coordinates)
