class Solution:
    def minimizedMaximum(self, n, quantities):
        lo = (sum(quantities) + n - 1) // n
        hi = max(quantities)
        while lo < hi:
            mid = (lo + hi) // 2
            if sum((x - 1) // mid + 1 for x in quantities) <= n:
                hi = mid
            else:
                lo = mid + 1
        return lo
