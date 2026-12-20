from random import choice


class RandomizedCollection:
    def __init__(self):
        self.values = []
        self.offset = []
        self.positions = {}

    def insert(self, val):
        pos = self.positions.setdefault(val, [])
        self.offset.append(len(pos))
        pos.append(len(self.values))
        self.values.append(val)
        return len(pos) == 1

    def remove(self, val):
        pos = self.positions.get(val)
        if not pos:
            return False
        i = pos.pop()
        v, j = self.values.pop(), self.offset.pop()
        if i < len(self.values):
            self.values[i], self.offset[i] = v, j
            self.positions[v][j] = i
        if not pos:
            del self.positions[val]
        return True

    def getRandom(self):
        return choice(self.values)
