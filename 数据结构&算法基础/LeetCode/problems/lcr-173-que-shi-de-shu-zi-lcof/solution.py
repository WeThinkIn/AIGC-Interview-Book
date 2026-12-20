class Solution:
    def takeAttendance(self, records):
        lo, hi = 0, len(records)
        while lo < hi:
            mid = (lo + hi) // 2
            if records[mid] == mid:
                lo = mid + 1
            else:
                hi = mid
        return lo
