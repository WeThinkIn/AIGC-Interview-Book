class MyHashSet:
    def __init__(self):
        self.bits = bytearray((1_000_000 >> 3) + 1)

    def add(self, key):
        self.bits[key >> 3] |= 1 << (key & 7)

    def remove(self, key):
        self.bits[key >> 3] &= ~(1 << (key & 7))

    def contains(self, key):
        return bool(self.bits[key >> 3] & (1 << (key & 7)))
