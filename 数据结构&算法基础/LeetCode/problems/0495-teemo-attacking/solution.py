class Solution:
    def findPoisonedDuration(self, timeSeries, duration):
        if not timeSeries or duration == 0:
            return 0
        return duration + sum(
            min(duration, timeSeries[i] - timeSeries[i - 1])
            for i in range(1, len(timeSeries))
        )
