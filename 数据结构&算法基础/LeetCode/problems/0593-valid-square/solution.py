from itertools import combinations


class Solution:
    def validSquare(self, p1, p2, p3, p4):
        dist = sorted(
            (a - c) ** 2 + (b - d) ** 2
            for (a, b), (c, d) in combinations((p1, p2, p3, p4), 2)
        )
        return 0 < dist[0] == dist[3] and dist[4] == dist[5] == 2 * dist[0]
