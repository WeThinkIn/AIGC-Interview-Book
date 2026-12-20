class Solution:
    def unSuitability(self, operate):
        def feasible(width):
            limit = (1 << (width + 1)) - 1
            states = limit
            for x in operate:
                states = ((states << x) | (states >> x)) & limit
                if not states:
                    return False
            return True

        lo = max(operate)
        hi = 2 * lo
        while lo < hi:
            mid = (lo + hi) // 2
            if feasible(mid):
                hi = mid
            else:
                lo = mid + 1
        return lo
