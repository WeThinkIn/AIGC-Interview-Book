from heapq import heappush, heappop, heapreplace


class _Rank:
    def __init__(self, name, score):
        self.key = (-score, name)

    def __lt__(self, other):
        return self.key > other.key


class SORTracker:
    def __init__(self):
        self.front = []
        self.rest = []

    def add(self, name, score):
        item = _Rank(name, score)
        if self.front and item.key < self.front[0].key:
            item = heapreplace(self.front, item)
        heappush(self.rest, item.key)

    def get(self):
        score, name = heappop(self.rest)
        heappush(self.front, _Rank(name, -score))
        return name
