from collections import deque


class Checkout:
    def __init__(self):
        self.line = deque()
        self.peaks = deque()

    def get_max(self):
        return self.peaks[0] if self.peaks else -1

    def add(self, value):
        while self.peaks and self.peaks[-1] < value:
            self.peaks.pop()
        self.peaks.append(value)
        self.line.append(value)

    def remove(self):
        if not self.line:
            return -1
        value = self.line.popleft()
        if self.peaks[0] == value:
            self.peaks.popleft()
        return value
