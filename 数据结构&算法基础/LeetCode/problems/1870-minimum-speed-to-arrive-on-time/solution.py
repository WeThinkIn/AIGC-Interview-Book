class Solution:
    def minSpeedOnTime(self, dist, hour):
        budget = round(hour * 100)
        if budget <= 100 * (len(dist) - 1):
            return -1

        def ok(v):
            whole = sum((dist[i] + v - 1) // v for i in range(len(dist) - 1))
            return (budget - 100 * whole) * v >= 100 * dist[-1]

        lo, hi = 1, 10**7
        while lo < hi:
            v = (lo + hi) // 2
            if ok(v):
                hi = v
            else:
                lo = v + 1
        return lo
