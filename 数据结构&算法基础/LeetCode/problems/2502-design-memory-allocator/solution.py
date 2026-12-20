from collections import defaultdict


class Allocator:
    def __init__(self, n):
        self.cells = bytearray(n)
        self.blocks = defaultdict(list)

    def allocate(self, size, mID):
        start = self.cells.find(bytes(size))
        if start < 0:
            return -1
        self.cells[start : start + size] = bytes([1]) * size
        self.blocks[mID].append((start, size))
        return start

    def freeMemory(self, mID):
        total = 0
        for start, size in self.blocks.pop(mID, []):
            self.cells[start : start + size] = bytes(size)
            total += size
        return total
