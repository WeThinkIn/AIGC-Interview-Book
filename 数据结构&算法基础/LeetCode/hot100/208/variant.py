class Trie:
    __slots__ = ("children", "terminal")

    def __init__(self):
        self.children = {}
        self.terminal = False

    def insert(self, word):
        node = self
        for ch in word:
            nxt = node.children.get(ch)
            if nxt is None:
                nxt = node.children[ch] = Trie()
            node = nxt
        node.terminal = True

    def _find(self, text):
        node = self
        for ch in text:
            node = node.children.get(ch)
            if node is None:
                break
        return node

    def search(self, word):
        node = self._find(word)
        return node is not None and node.terminal

    def startsWith(self, prefix):
        return self._find(prefix) is not None
