from heapq import heappush, heappop


class Solution:
    def mostBooked(self, n, meetings):
        available = list(range(n))
        occupied = []
        usage = [0] * n
        meetings.sort()
        for start, end in meetings:
            while occupied and occupied[0][0] <= start:
                heappush(available, heappop(occupied)[1])
            if available:
                room = heappop(available)
            else:
                ready, room = heappop(occupied)
                end += ready - start
            usage[room] += 1
            heappush(occupied, (end, room))
        return usage.index(max(usage))
