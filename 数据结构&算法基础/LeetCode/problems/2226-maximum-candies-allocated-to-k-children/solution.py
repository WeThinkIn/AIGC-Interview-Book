class Solution:
    def maximumCandies(self, candies, k):
        lo, hi = 0, min(max(candies), sum(candies) // k)
        while lo < hi:
            size = (lo + hi + 1) // 2
            count = 0
            for a in candies:
                count += a // size
                if count >= k:
                    break
            if count >= k:
                lo = size
            else:
                hi = size - 1
        return lo
