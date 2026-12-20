class Solution:
    def findMinDifference(self, timePoints):
        if len(timePoints) > 1440:
            return 0
        minutes = sorted(int(x[:2]) * 60 + int(x[3:]) for x in timePoints)
        best = 1440 + minutes[0] - minutes[-1]
        for i in range(1, len(minutes)):
            delta = minutes[i] - minutes[i - 1]
            if delta < best:
                best = delta
        return best
