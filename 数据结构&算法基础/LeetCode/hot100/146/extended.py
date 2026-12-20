class LRUCache:
    def __init__(self, capacity):
        self.free = capacity
        self.values = [-1] * 10001
        self.prev = [10001] * 10002
        self.next = [10001] * 10002

    def _recent(self, key):
        prev, nxt = self.prev, self.next
        if nxt[key] == 10001:
            return
        left, right = prev[key], nxt[key]
        nxt[left], prev[right] = right, left
        tail = prev[10001]
        nxt[tail], prev[key] = key, tail
        nxt[key], prev[10001] = 10001, key

    def get(self, key):
        value = self.values[key]
        if value != -1:
            self._recent(key)
        return value

    def put(self, key, value):
        if self.values[key] != -1:
            self._recent(key)
        else:
            prev, nxt = self.prev, self.next
            if self.free:
                self.free -= 1
            else:
                old = nxt[10001]
                self.values[old] = -1
                first = nxt[old]
                nxt[10001], prev[first] = first, 10001
            tail = prev[10001]
            nxt[tail], prev[key] = key, tail
            nxt[key], prev[10001] = 10001, key
        self.values[key] = value
