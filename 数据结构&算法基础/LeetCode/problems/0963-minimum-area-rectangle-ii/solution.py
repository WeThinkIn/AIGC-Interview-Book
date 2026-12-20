from itertools import combinations
from collections import defaultdict


class Solution:
    def minAreaFreeRect(self, points):
        groups = defaultdict(list)
        best = float("inf")
        for (x, y), (u, v) in combinations(points, 2):
            key = (x + u, y + v, (x - u) ** 2 + (y - v) ** 2)
            for a, b in groups[key]:
                area = abs((x - a) * (v - b) - (y - b) * (u - a))
                if 0 < area < best:
                    best = area
            groups[key].append((x, y))
        return 0 if best == float("inf") else best
