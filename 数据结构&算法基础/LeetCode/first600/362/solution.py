from collections import deque


class HitCounter:
    def __init__(self):
        self.q = deque()
        self.total = 0

    def _expire(self, t):
        while self.q and self.q[0][0] <= t - 300:
            self.total -= self.q.popleft()[1]

    def hit(self, timestamp):
        self._expire(timestamp)
        if self.q and self.q[-1][0] == timestamp:
            self.q[-1][1] += 1
        else:
            self.q.append([timestamp, 1])
        self.total += 1

    def getHits(self, timestamp):
        self._expire(timestamp)
        return self.total
