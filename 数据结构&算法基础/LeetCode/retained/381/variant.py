from random import choice


class RandomizedCollection:
    def __init__(self):
        self.data = []
        self.index = {}

    def insert(self, val):
        slots = self.index.get(val)
        fresh = slots is None
        if fresh:
            slots = self.index[val] = {}
        slots[len(self.data)] = None
        self.data.append(val)
        return fresh

    def remove(self, val):
        positions = self.index.get(val)
        if positions is None:
            return False
        i, _ = positions.popitem()
        x = self.data.pop()
        if i != len(self.data):
            self.data[i] = x
            tail = self.index[x]
            del tail[len(self.data)]
            tail[i] = None
        if not positions:
            del self.index[val]
        return True

    def getRandom(self):
        return choice(self.data)
