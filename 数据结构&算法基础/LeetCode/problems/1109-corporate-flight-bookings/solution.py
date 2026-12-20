from itertools import accumulate


class Solution:
    def corpFlightBookings(self, bookings, n):
        diff = [0] * n
        for a, b, k in bookings:
            diff[a - 1] += k
            if b < n:
                diff[b] -= k
        return list(accumulate(diff))
