class Solution:
    def minCostConnectPoints(self, points):
        n = len(points)
        best = [float("inf")] * n
        best[0] = 0
        used = bytearray(n)
        total = 0
        for _ in range(n):
            v = min((j for j in range(n) if not used[j]), key=best.__getitem__)
            used[v] = 1
            total += best[v]
            x, y = points[v]
            for j, (a, b) in enumerate(points):
                if not used[j]:
                    d = abs(a - x) + abs(b - y)
                    if d < best[j]:
                        best[j] = d
        return total
