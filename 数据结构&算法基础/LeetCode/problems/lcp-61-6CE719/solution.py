class Solution:
    def temperatureTrend(self, temperatureA, temperatureB):
        cur = best = 0
        for i in range(1, len(temperatureA)):
            a = temperatureA[i] - temperatureA[i - 1]
            b = temperatureB[i] - temperatureB[i - 1]
            if a * b > 0 or a == b == 0:
                cur += 1
                best = max(best, cur)
            else:
                cur = 0
        return best
