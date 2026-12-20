class Solution:
    def minDistance(self, houses, k):
        houses.sort()
        n = len(houses)
        if k == n:
            return 0
        cost = [[0] * n for _ in range(n)]
        for l in range(n - 2, -1, -1):
            for r in range(l + 1, n):
                cost[l][r] = houses[r] - houses[l] + cost[l + 1][r - 1]
        old = [0] + [float("inf")] * n
        for bins in range(1, k + 1):
            new = [float("inf")] * (n + 1)

            def fill(l, r, a, b):
                if l > r:
                    return
                i = (l + r) // 2
                v, j = min(
                    (old[x] + cost[x][i - 1], x) for x in range(a, min(i - 1, b) + 1)
                )
                new[i] = v
                fill(l, i - 1, a, j)
                fill(i + 1, r, j, b)

            fill(bins, n - k + bins, bins - 1, n - k + bins - 1)
            old = new
        return old[n]
