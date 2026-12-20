class _Entry:
    __slots__ = ("key", "value", "previous", "following")

    def __init__(self, key, value):
        self.key = key
        self.value = value
        self.previous = None
        self.following = None


class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.by_key = {}
        self.first, self.last = _Entry(None, None), _Entry(None, None)
        self.first.following = self.last
        self.last.previous = self.first

    def _remove(self, node):
        node.previous.following = node.following
        node.following.previous = node.previous

    def _append(self, node):
        node.previous = self.last.previous
        node.following = self.last
        self.last.previous.following = node
        self.last.previous = node

    def get(self, key: int) -> int:
        node = self.by_key.get(key)
        if node is None:
            return -1
        self._remove(node)
        self._append(node)
        return node.value

    def put(self, key: int, value: int) -> None:
        node = self.by_key.get(key)
        if node is None:
            if len(self.by_key) == self.capacity:
                # 复用被淘汰的节点，减少缓存反复满载时的小对象分配。
                node = self.first.following
                self._remove(node)
                del self.by_key[node.key]
                node.key = key
                node.value = value
            else:
                node = _Entry(key, value)
            self.by_key[key] = node
        else:
            self._remove(node)
            node.value = value
        self._append(node)
