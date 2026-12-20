class RLEIterator:
    def __init__(self, encoding):
        self.data = encoding
        self.i = 0
        self.left = encoding[0]

    def next(self, n):
        while self.i < len(self.data):
            if n <= self.left:
                self.left -= n
                return self.data[self.i + 1]
            n -= self.left
            self.i += 2
            if self.i < len(self.data):
                self.left = self.data[self.i]
        return -1
