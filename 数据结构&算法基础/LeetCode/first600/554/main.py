from collections import Counter


class Solution:
    def leastBricks(self, wall):
        cuts = Counter()
        for row in wall:
            pos = 0
            for i in range(len(row) - 1):
                pos += row[i]
                cuts[pos] += 1
        return len(wall) - max(cuts.values(), default=0)
