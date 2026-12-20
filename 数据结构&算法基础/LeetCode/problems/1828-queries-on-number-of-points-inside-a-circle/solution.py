class Solution:
    def countPoints(self, points, queries):
        return [
            sum((x - u) ** 2 + (y - v) ** 2 <= r * r for x, y in points)
            for u, v, r in queries
        ]
