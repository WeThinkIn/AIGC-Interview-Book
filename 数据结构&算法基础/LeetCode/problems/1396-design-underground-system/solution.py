from collections import defaultdict


class UndergroundSystem:
    def __init__(self):
        self.inbound = {}
        self.stats = defaultdict(lambda: [0, 0])

    def checkIn(self, id, stationName, t):
        self.inbound[id] = (stationName, t)

    def checkOut(self, id, stationName, t):
        station, start = self.inbound.pop(id)
        data = self.stats[station, stationName]
        data[0] += t - start
        data[1] += 1

    def getAverageTime(self, startStation, endStation):
        total, count = self.stats[startStation, endStation]
        return total / count
