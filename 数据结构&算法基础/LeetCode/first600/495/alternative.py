class Solution:
    def findPoisonedDuration(self, timeSeries, duration):
        if not timeSeries:
            return 0
        end = timeSeries[0]
        total = 0
        for start in timeSeries:
            next_end = start + duration
            total += next_end - (start if start > end else end)
            end = next_end
        return total
