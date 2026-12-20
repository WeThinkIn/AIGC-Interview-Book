from collections import OrderedDict, defaultdict


class LFUCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.keys = {}
        self.lists = defaultdict(OrderedDict)
        self.minimum = 0

    def get(self, key):
        entry = self.keys.get(key)
        if entry is None:
            return -1
        freq = entry[1]
        group = self.lists[freq]
        del group[key]
        if not group:
            del self.lists[freq]
            if freq == self.minimum:
                self.minimum += 1
        entry[1] += 1
        self.lists[freq + 1][key] = None
        return entry[0]

    def put(self, key, value):
        if self.capacity == 0:
            return
        if key in self.keys:
            self.get(key)
            self.keys[key][0] = value
            return
        if len(self.keys) == self.capacity:
            g = self.lists[self.minimum]
            victim, _ = g.popitem(last=False)
            del self.keys[victim]
            if not g:
                del self.lists[self.minimum]
        self.keys[key] = [value, 1]
        self.lists[1][key] = None
        self.minimum = 1
