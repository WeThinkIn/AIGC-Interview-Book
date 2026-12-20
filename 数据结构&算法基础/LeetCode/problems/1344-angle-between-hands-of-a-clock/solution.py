class Solution:
    def angleClock(self, hour, minutes):
        difference = abs((hour % 12) * 30 - 5.5 * minutes)
        return min(difference, 360 - difference)
