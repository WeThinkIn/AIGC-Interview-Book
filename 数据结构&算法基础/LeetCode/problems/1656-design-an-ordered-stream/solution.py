class OrderedStream:
    def __init__(self, n):
        self.data = [None] * (n + 1)
        self.pos = 1

    def insert(self, idKey, value):
        self.data[idKey] = value
        start = self.pos
        while self.pos < len(self.data) and self.data[self.pos] is not None:
            self.pos += 1
        return self.data[start : self.pos]
