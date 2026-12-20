class Solution:
    def insert(
        self, intervals: list[list[int]], newInterval: list[int]
    ) -> list[list[int]]:
        lo, hi = newInterval
        result = []
        i, n = 0, len(intervals)
        while i < n and intervals[i][1] < lo:
            result.append(intervals[i])
            i += 1
        while i < n and intervals[i][0] <= hi:
            a, b = intervals[i]
            lo, hi = min(a, lo), max(b, hi)
            i += 1
        result.append([lo, hi])
        result.extend(intervals[j] for j in range(i, n))
        return result
