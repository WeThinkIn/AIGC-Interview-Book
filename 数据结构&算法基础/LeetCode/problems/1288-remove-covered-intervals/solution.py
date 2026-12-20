class Solution:
    def removeCoveredIntervals(self, intervals):
        right = -1
        total = 0
        for a, b in sorted(intervals, key=lambda pair: (pair[0], -pair[1])):
            if b > right:
                right = b
                total += 1
        return total
