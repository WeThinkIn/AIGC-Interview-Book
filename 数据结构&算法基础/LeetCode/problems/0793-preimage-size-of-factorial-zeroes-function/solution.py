class Solution:
    def preimageSizeFZF(self, k):
        def zeros(x):
            total = 0
            while x:
                x //= 5
                total += x
            return total

        lo, hi = 0, 5 * k
        while lo < hi:
            mid = (lo + hi) // 2
            if zeros(mid) < k:
                lo = mid + 1
            else:
                hi = mid
        return 5 if zeros(lo) == k else 0
