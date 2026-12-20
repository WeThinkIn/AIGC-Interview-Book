class Solution:
    def minCost(self, houses, cost, m, n, target):
        inf = 10**10
        prev = [[inf] * n for _ in range(target + 1)]
        for col in range(n):
            if houses[0] in (0, col + 1):
                prev[1][col] = 0 if houses[0] else cost[0][col]
        for i in range(1, m):
            cur = [[inf] * n for _ in range(target + 1)]
            colors = range(n) if not houses[i] else (houses[i] - 1,)
            for g in range(max(1, target - (m - i - 1)), min(target, i + 1) + 1):
                one = two = inf
                idx = -1
                for j, v in enumerate(prev[g - 1]):
                    if v < one:
                        one, two, idx = v, one, j
                    elif v < two:
                        two = v
                for j in colors:
                    best = min(prev[g][j], two if j == idx else one)
                    cur[g][j] = best + (0 if houses[i] else cost[i][j])
            prev = cur
        ans = min(prev[target])
        return ans if ans < inf else -1
