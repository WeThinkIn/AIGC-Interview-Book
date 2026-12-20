class Skiplist:
    class Node:
        __slots__ = ("value", "links", "count")

        def __init__(self, x, h):
            self.value = x
            self.links = [None] * h
            self.count = 1

    def __init__(self):
        self.head = self.Node(-1, 20)
        self.height = 1
        self.seed = 2463534242

    def _level(self):
        x = self.seed
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= x >> 17
        x ^= (x << 5) & 0xFFFFFFFF
        self.seed = x
        h = 1
        while h < 20 and x & 1:
            h += 1
            x >>= 1
        return h

    def _before(self, v):
        prev = [self.head] * self.height
        p = self.head
        for i in range(self.height - 1, -1, -1):
            q = p.links[i]
            while q and q.value < v:
                p = q
                q = p.links[i]
            prev[i] = p
        return prev, p.links[0]

    def search(self, target):
        _, q = self._before(target)
        return q is not None and q.value == target

    def add(self, num):
        prev, q = self._before(num)
        if q and q.value == num:
            q.count += 1
            return
        h = self._level()
        if h > self.height:
            prev.extend([self.head] * (h - self.height))
            self.height = h
        node = self.Node(num, h)
        for i in range(h):
            node.links[i] = prev[i].links[i]
            prev[i].links[i] = node

    def erase(self, num):
        prev, q = self._before(num)
        if not q or q.value != num:
            return False
        q.count -= 1
        if not q.count:
            for i, nxt in enumerate(q.links):
                prev[i].links[i] = nxt
            while self.height > 1 and not self.head.links[self.height - 1]:
                self.height -= 1
        return True
