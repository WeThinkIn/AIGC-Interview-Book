from functools import cache
from itertools import groupby


class Solution:
    def removeBoxes(self, boxes):
        sizes, prior, last = [], [], {}
        for color, run in groupby(boxes):
            prior.append(last.get(color, -1))
            last[color] = len(sizes)
            sizes.append(sum(1 for _ in run))

        @cache
        def best(i, j, extra):
            if i > j:
                return 0
            count = sizes[j] + extra
            ans = best(i, j - 1, 0) + count * count
            p = prior[j]
            while p >= i:
                ans = max(ans, best(p + 1, j - 1, 0) + best(i, p, count))
                p = prior[p]
            return ans

        return best(0, len(sizes) - 1, 0)
