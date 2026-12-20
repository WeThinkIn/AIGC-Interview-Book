from collections import OrderedDict


class LFUCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.values = {}
        self.groups = {}
        self.low = 0

    def _touch(self, key, value):
        old, _ = self.values[key]
        bucket = self.groups[old]
        del bucket[key]
        if not bucket:
            del self.groups[old]
            if old == self.low:
                self.low += 1
        self.values[key] = (old + 1, value)
        self.groups.setdefault(old + 1, OrderedDict())[key] = None

    def get(self, key):
        if key not in self.values:
            return -1
        value = self.values[key][1]
        self._touch(key, value)
        return value

    def put(self, key, value):
        if not self.capacity:
            return
        if key in self.values:
            self._touch(key, value)
            return
        if len(self.values) == self.capacity:
            least = self.groups[self.low]
            victim, _ = least.popitem(last=False)
            del self.values[victim]
            if not least:
                del self.groups[self.low]
        self.low = 1
        self.values[key] = (1, value)
        self.groups.setdefault(1, OrderedDict())[key] = None
