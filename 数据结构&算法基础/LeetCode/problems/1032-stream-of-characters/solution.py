from collections import deque


class StreamChecker:
    def __init__(self, words):
        self.trie = {}
        self.buf = deque(maxlen=max(map(len, words)))
        for w in words:
            p = self.trie
            for c in reversed(w):
                p = p.setdefault(c, {})
            p[None] = True

    def query(self, letter):
        self.buf.append(letter)
        p = self.trie
        for c in reversed(self.buf):
            p = p.get(c)
            if p is None:
                return False
            if None in p:
                return True
        return False
