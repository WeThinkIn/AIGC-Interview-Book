class Solution:
    def minDays(self, bloomDay, m, k):
        if m * k > len(bloomDay):
            return -1
        lo, hi = min(bloomDay), max(bloomDay)
        while lo < hi:
            mid = (lo + hi) // 2
            made = run = 0
            for x in bloomDay:
                if x > mid:
                    run = 0
                else:
                    run += 1
                    if run == k:
                        run = 0
                        made += 1
                        if made == m:
                            break
            if made >= m:
                hi = mid
            else:
                lo = mid + 1
        return lo
