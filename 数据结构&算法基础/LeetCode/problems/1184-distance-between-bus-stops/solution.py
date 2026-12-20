class Solution:
    def distanceBetweenBusStops(self, distance, start, destination):
        if start > destination:
            start, destination = destination, start
        clock = sum(distance[i] for i in range(start, destination))
        return min(clock, sum(distance) - clock)
