class Solution:
    def maximumUnits(self, boxTypes, truckSize):
        buckets = [0] * 1001
        for count, units in boxTypes:
            buckets[units] += count
        total = 0
        for units in range(1000, 0, -1):
            take = min(buckets[units], truckSize)
            total += take * units
            truckSize -= take
            if not truckSize:
                break
        return total
