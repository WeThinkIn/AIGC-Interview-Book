class Solution:
    def minTime(self, time, m):
        if m >= len(time):
            return 0
        lo, hi = 0, sum(time) - max(time)
        while lo < hi:
            bound = (lo + hi) // 2
            used, free, days = 0, 0, 1
            for current in time:
                x = current
                if x > free:
                    x, free = free, x
                used += x
                if used > bound:
                    days += 1
                    if days > m:
                        break
                    used, free = 0, current
            if days > m:
                lo = bound + 1
            else:
                hi = bound
        return lo
