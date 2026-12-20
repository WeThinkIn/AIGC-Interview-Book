from bisect import bisect_left
from collections import defaultdict


class Solution:
    def circleGame(self, toys, circles, r):
        rows = defaultdict(list)
        for x, y in circles:
            rows[x].append(y)
        for ys in rows.values():
            ys.sort()
        result = 0
        for x, y, radius in toys:
            gap = r - radius
            if gap < 0:
                continue
            for col in range(x - gap, x + gap + 1):
                ys = rows.get(col)
                if ys:
                    slack = gap * gap - (col - x) ** 2
                    k = bisect_left(ys, y)
                    if (k < len(ys) and (ys[k] - y) ** 2 <= slack) or (
                        k and (ys[k - 1] - y) ** 2 <= slack
                    ):
                        result += 1
                        break
        return result
