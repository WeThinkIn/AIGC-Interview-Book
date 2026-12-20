from random import choice


class RandomizedCollection:
    def __init__(self):
        self.data = []
        self.where = {}

    def insert(self, val):
        positions = self.where.setdefault(val, set())
        positions.add(len(self.data))
        self.data.append(val)
        return len(positions) == 1

    def remove(self, val):
        if val not in self.where:
            return False
        slots = self.where[val]
        pos = slots.pop()
        last = self.data.pop()
        if pos < len(self.data):
            dest = self.where[last]
            dest.remove(len(self.data))
            dest.add(pos)
            self.data[pos] = last
        if not slots:
            del self.where[val]
        return True

    def getRandom(self):
        return choice(self.data)
