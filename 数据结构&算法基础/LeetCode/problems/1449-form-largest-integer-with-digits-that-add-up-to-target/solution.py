class Solution:
    def largestNumber(self, cost, target):
        best = [0] + [-target - 1] * target
        for c in set(cost):
            for i in range(c, target + 1):
                best[i] = max(best[i], best[i - c] + 1)
        if best[target] < 0:
            return "0"
        out = []
        for d in range(9, 0, -1):
            c = cost[d - 1]
            while target >= c and best[target - c] == best[target] - 1:
                out.append(str(d))
                target -= c
        return "".join(out)
