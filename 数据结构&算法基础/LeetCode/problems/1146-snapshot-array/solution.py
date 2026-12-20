from bisect import bisect_right


class SnapshotArray:
    def __init__(self, length):
        self.history = [[] for _ in range(length)]
        self.version = 0

    def set(self, index, val):
        h = self.history[index]
        if h and h[-1][0] == self.version:
            h[-1] = (self.version, val)
        else:
            h.append((self.version, val))

    def snap(self):
        self.version += 1
        return self.version - 1

    def get(self, index, snap_id):
        h = self.history[index]
        i = bisect_right(h, snap_id, key=lambda p: p[0])
        return h[i - 1][1] if i else 0
