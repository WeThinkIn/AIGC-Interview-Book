from heapq import heappop, heappush


class Solution:
    def minRefuelStops(self, target, startFuel, stations):
        reach = startFuel
        i = stops = 0
        fuels = []
        while reach < target:
            while i < len(stations) and stations[i][0] <= reach:
                heappush(fuels, -stations[i][1])
                i += 1
            if not fuels:
                return -1
            reach -= heappop(fuels)
            stops += 1
        return stops
