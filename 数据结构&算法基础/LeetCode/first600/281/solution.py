from collections import deque


class ZigzagIterator:
    def __init__(self, v1, v2):
        self.q = deque((v, 0) for v in (v1, v2) if v)

    def next(self):
        v, i = self.q.popleft()
        if i + 1 < len(v):
            self.q.append((v, i + 1))
        return v[i]

    def hasNext(self):
        return bool(self.q)
