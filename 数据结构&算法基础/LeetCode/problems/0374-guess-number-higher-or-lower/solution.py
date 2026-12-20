class Solution:
    def guessNumber(self, n):
        lo, hi = 1, n
        while lo < hi:
            mid = (lo + hi) // 2
            result = guess(mid)
            if result < 0:
                hi = mid - 1
            elif result > 0:
                lo = mid + 1
            else:
                return mid
        return lo
