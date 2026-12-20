class Solution:
    def findKthNumber(self, m, n, k):
        if m > n:
            m, n = n, m
        lo, hi = 1, k
        while lo < hi:
            x = (lo + hi) // 2
            full = min(m, x // n)
            count = full * n + sum(x // i for i in range(full + 1, min(m, x) + 1))
            if count >= k:
                hi = x
            else:
                lo = x + 1
        return lo
