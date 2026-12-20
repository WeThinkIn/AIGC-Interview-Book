from collections import OrderedDict


class Bucket:
    def __init__(self, count):
        self.count = count
        self.keys = OrderedDict()
        self.prev = self.next = self


class AllOne:
    def __init__(self):
        self.root = Bucket(0)
        self.where = {}

    def _after(self, left, count):
        node = Bucket(count)
        node.prev, node.next = left, left.next
        left.next.prev = left.next = node
        return node

    def _move(self, key, old, new):
        if new is not None:
            self.where[key] = new
            new.keys[key] = None
        else:
            del self.where[key]
        if old is not self.root:
            del old.keys[key]
            if not old.keys:
                old.prev.next = old.next
                old.next.prev = old.prev

    def inc(self, key):
        cur = self.where.get(key, self.root)
        nxt = cur.next
        if nxt.count != cur.count + 1:
            nxt = self._after(cur, cur.count + 1)
        self._move(key, cur, nxt)

    def dec(self, key):
        cur = self.where[key]
        prev = cur.prev
        if cur.count == 1:
            prev = None
        elif prev.count != cur.count - 1:
            prev = self._after(prev, cur.count - 1)
        self._move(key, cur, prev)

    def getMaxKey(self):
        return next(iter(self.root.prev.keys), "")

    def getMinKey(self):
        return next(iter(self.root.next.keys), "")
