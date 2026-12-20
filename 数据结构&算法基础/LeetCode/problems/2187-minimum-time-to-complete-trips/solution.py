class Solution:
    def minimumTime(self, time, totalTrips):
        lo = 0
        fast = min(time)
        hi = fast * totalTrips
        while lo < hi:
            mid = (lo + hi) // 2
            trips = 0
            for t in time:
                trips += mid // t
                if trips >= totalTrips:
                    break
            if trips >= totalTrips:
                hi = mid
            else:
                lo = mid + 1
        return lo
