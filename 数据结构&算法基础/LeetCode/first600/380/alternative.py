from random import choice


class RandomizedSet:
    def __init__(self):
        self.data = []
        self.pos = {}

    def insert(self, val):
        i = self.pos.setdefault(val, len(self.data))
        if i < len(self.data):
            return False
        self.data.append(val)
        return True

    def remove(self, val):
        i = self.pos.pop(val, None)
        if i is None:
            return False
        last = self.data.pop()
        if val != last:
            self.pos[last] = i
            self.data[i] = last
        return True

    def getRandom(self):
        return choice(self.data)
