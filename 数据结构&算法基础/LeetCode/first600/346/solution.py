from collections import deque


class MovingAverage:
    def __init__(self, size):
        self.q = deque()
        self.limit = size
        self.total = 0

    def next(self, val):
        self.q.append(val)
        self.total += val
        if len(self.q) > self.limit:
            self.total -= self.q.popleft()
        return self.total / len(self.q)
