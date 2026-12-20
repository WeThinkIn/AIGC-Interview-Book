from heapq import heappush, heappop


class SmallestInfiniteSet:
    def __init__(self):
        self.bound = 1
        self.heap = []
        self.added = set()

    def popSmallest(self):
        if self.heap:
            x = heappop(self.heap)
            self.added.remove(x)
            return x
        x = self.bound
        self.bound += 1
        return x

    def addBack(self, num):
        if num < self.bound and num not in self.added:
            self.added.add(num)
            heappush(self.heap, num)
