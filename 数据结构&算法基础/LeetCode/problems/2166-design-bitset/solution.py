class Bitset:
    def __init__(self, size):
        self.data = bytearray(size)
        self.inverted = 0
        self.ones = 0

    def fix(self, idx):
        if self.data[idx] == self.inverted:
            self.data[idx] ^= 1
            self.ones += 1

    def unfix(self, idx):
        if self.data[idx] != self.inverted:
            self.data[idx] ^= 1
            self.ones -= 1

    def flip(self):
        self.inverted ^= 1
        self.ones = len(self.data) - self.ones

    def all(self):
        return self.ones == len(self.data)

    def one(self):
        return self.ones > 0

    def count(self):
        return self.ones

    def toString(self):
        table = b"10" if self.inverted else b"01"
        return self.data.translate(table + bytes(254)).decode("ascii")
