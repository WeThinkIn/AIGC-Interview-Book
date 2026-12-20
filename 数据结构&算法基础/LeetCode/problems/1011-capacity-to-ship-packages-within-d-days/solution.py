class Solution:
    def shipWithinDays(self, weights, days):
        lo, hi = max(weights), sum(weights)
        while lo < hi:
            cap = (lo + hi) // 2
            used = 1
            load = 0
            for w in weights:
                if load + w > cap:
                    used += 1
                    if used > days:
                        break
                    load = 0
                load += w
            if used <= days:
                hi = cap
            else:
                lo = cap + 1
        return lo
