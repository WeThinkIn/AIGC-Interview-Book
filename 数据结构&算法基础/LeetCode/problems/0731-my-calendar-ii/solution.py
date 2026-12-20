class MyCalendarTwo:
    def __init__(self):
        self.offset = {}
        self.peak = {}

    def _update(self, left, right, change, node=1, lo=0, hi=10**9):
        if left <= lo and hi <= right:
            self.offset[node] = self.offset.get(node, 0) + change
            self.peak[node] = self.peak.get(node, 0) + change
            return
        mid = (lo + hi) // 2
        if left < mid:
            self._update(left, right, change, 2 * node, lo, mid)
        if mid < right:
            self._update(left, right, change, 2 * node + 1, mid, hi)
        self.peak[node] = self.offset.get(node, 0) + max(
            self.peak.get(2 * node, 0), self.peak.get(2 * node + 1, 0)
        )

    def book(self, startTime, endTime):
        self._update(startTime, endTime, 1)
        if self.peak[1] > 2:
            self._update(startTime, endTime, -1)
            return False
        return True
