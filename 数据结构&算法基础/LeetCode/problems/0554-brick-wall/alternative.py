from collections import Counter
from itertools import accumulate, chain


class Solution:
    def leastBricks(self, wall):
        counts = Counter(chain.from_iterable(accumulate(row[:-1]) for row in wall))
        return len(wall) - max(counts.values(), default=0)
