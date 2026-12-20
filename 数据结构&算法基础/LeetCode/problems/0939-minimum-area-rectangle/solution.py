from collections import defaultdict
from itertools import combinations


class Solution:
    def minAreaRect(self, points):
        rows = defaultdict(list)
        if len({x for x, y in points}) >= len({y for x, y in points}):
            for x, y in points:
                rows[x].append(y)
        else:
            for x, y in points:
                rows[y].append(x)
        last = {}
        ans = float("inf")
        for x in sorted(rows):
            for y, z in combinations(sorted(rows[x]), 2):
                key = (y, z)
                if key in last:
                    ans = min(ans, (x - last[key]) * (z - y))
                last[key] = x
        return 0 if ans == float("inf") else ans
