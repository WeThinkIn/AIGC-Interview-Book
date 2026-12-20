class WordDictionary:
    def __init__(self):
        self.root = {}

    def addWord(self, word):
        p = self.root
        for ch in word:
            if ch not in p:
                p[ch] = {}
            p = p[ch]
        p[None] = True

    def search(self, word):
        def match(p, i):
            while i < len(word):
                c = word[i]
                if c == ".":
                    return any(
                        match(child, i + 1)
                        for key, child in p.items()
                        if key is not None
                    )
                p = p.get(c)
                if p is None:
                    return False
                i += 1
            return None in p

        return match(self.root, 0)
