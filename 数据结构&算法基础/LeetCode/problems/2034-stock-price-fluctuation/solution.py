from heapq import heappush, heappop


class StockPrice:
    def __init__(self):
        self.prices = {}
        self.high = []
        self.low = []
        self.last = 0

    def update(self, timestamp, price):
        self.prices[timestamp] = price
        self.last = max(self.last, timestamp)
        heappush(self.high, (-price, timestamp))
        heappush(self.low, (price, timestamp))

    def current(self):
        return self.prices[self.last]

    def maximum(self):
        while -self.high[0][0] != self.prices[self.high[0][1]]:
            heappop(self.high)
        return -self.high[0][0]

    def minimum(self):
        while self.low[0][0] != self.prices[self.low[0][1]]:
            heappop(self.low)
        return self.low[0][0]
