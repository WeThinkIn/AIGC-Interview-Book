class Solution:
    def minimumPerimeter(self, neededApples):
        def count(r):
            return 2 * r * (r + 1) * (2 * r + 1)

        lo, hi = 0, 1
        while count(hi) < neededApples:
            hi *= 2
        while lo < hi:
            mid = (lo + hi) // 2
            if count(mid) >= neededApples:
                hi = mid
            else:
                lo = mid + 1
        return lo * 8
