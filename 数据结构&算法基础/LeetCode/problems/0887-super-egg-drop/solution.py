class Solution:
    def superEggDrop(self, k, n):
        def enough(moves):
            choose = 1
            total = 0
            for i in range(1, min(k, moves) + 1):
                choose = choose * (moves - i + 1) // i
                total += choose
                if total >= n:
                    return True
            return False

        lo, hi = 1, n
        while lo < hi:
            mid = (lo + hi) // 2
            if enough(mid):
                hi = mid
            else:
                lo = mid + 1
        return lo
