from collections import defaultdict
from heapq import heappush, heappop


class NumberContainers:
    def __init__(self):
        self.values = {}
        self.indices = defaultdict(list)

    def change(self, index, number):
        if self.values.get(index) == number:
            return
        self.values[index] = number
        heappush(self.indices[number], index)

    def find(self, number):
        q = self.indices.get(number)
        while q and self.values[q[0]] != number:
            heappop(q)
        return q[0] if q else -1
