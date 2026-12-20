class Solution:
    def maxBuilding(self, n, restrictions):
        bounds = [[1, 0]] + sorted([i, h] for i, h in restrictions)
        if bounds[-1][0] != n:
            bounds.append([n, n - 1])
        for j in range(1, len(bounds)):
            i, h = bounds[j - 1]
            bounds[j][1] = min(bounds[j][1], h + bounds[j][0] - i)
        ans = 0
        for j in range(len(bounds) - 2, -1, -1):
            x, a = bounds[j]
            y, b = bounds[j + 1]
            a = min(a, b + y - x)
            bounds[j][1] = a
            ans = max(ans, (a + b + y - x) // 2)
        return ans
