class Vector2D:
    def __init__(self, vec):
        self.a = vec
        self.i = self.j = 0

    def hasNext(self):
        while self.i < len(self.a) and self.j == len(self.a[self.i]):
            self.i += 1
            self.j = 0
        return self.i < len(self.a)

    def next(self):
        if not self.hasNext():
            raise StopIteration
        v = self.a[self.i][self.j]
        self.j += 1
        return v
