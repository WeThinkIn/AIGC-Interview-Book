class Fancy:
    MOD = 1000000007

    def __init__(self):
        self.values = []
        self.factor = 1
        self.inv = 1
        self.shift = 0
        self.cache = {}

    def append(self, val):
        self.values.append((val - self.shift) * self.inv % self.MOD)

    def addAll(self, inc):
        self.shift = (self.shift + inc) % self.MOD

    def multAll(self, m):
        if m not in self.cache:
            self.cache[m] = pow(m, -1, self.MOD)
        self.factor = self.factor * m % self.MOD
        self.inv = self.inv * self.cache[m] % self.MOD
        self.shift = self.shift * m % self.MOD

    def getIndex(self, idx):
        if idx >= len(self.values):
            return -1
        return (self.values[idx] * self.factor + self.shift) % self.MOD
