from heapq import heappop, heappush


class SeatManager:
    def __init__(self, n):
        self.next_id = 1
        self.free = []

    def reserve(self):
        if self.free:
            return heappop(self.free)
        seat = self.next_id
        self.next_id += 1
        return seat

    def unreserve(self, seatNumber):
        heappush(self.free, seatNumber)
