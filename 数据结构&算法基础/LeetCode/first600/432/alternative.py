class Group:
    __slots__ = ("freq", "keys", "prev", "next")

    def __init__(self, freq):
        self.freq = freq
        self.keys = []
        self.prev = self.next = self


class AllOne:
    def __init__(self):
        self.head = Group(0)
        self.pos = {}

    def _change(self, key, delta):
        old, i = self.pos.get(key, (self.head, 0))
        target = old.freq + delta
        if target:
            left = old if delta > 0 else old.prev
            dest = old.next if delta > 0 else left
            if dest.freq != target:
                dest = Group(target)
                dest.prev = left
                dest.next = left.next
                left.next.prev = dest
                left.next = dest
            self.pos[key] = (dest, len(dest.keys))
            dest.keys.append(key)
        else:
            del self.pos[key]
        if old is self.head:
            return
        last = old.keys.pop()
        if i < len(old.keys):
            old.keys[i] = last
            self.pos[last] = (old, i)
        if not old.keys:
            old.prev.next = old.next
            old.next.prev = old.prev

    def inc(self, key):
        self._change(key, 1)

    def dec(self, key):
        self._change(key, -1)

    def getMaxKey(self):
        return self.head.prev.keys[-1] if self.pos else ""

    def getMinKey(self):
        return self.head.next.keys[-1] if self.pos else ""
