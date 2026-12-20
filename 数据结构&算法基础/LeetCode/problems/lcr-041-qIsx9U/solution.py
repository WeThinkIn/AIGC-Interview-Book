from collections import deque


class MovingAverage:
    def __init__(self, size):
        self.width = size
        self.window = deque()
        self.total = 0

    def next(self, val):
        self.window.append(val)
        self.total += val
        if len(self.window) > self.width:
            self.total -= self.window.popleft()
        return self.total / len(self.window)
