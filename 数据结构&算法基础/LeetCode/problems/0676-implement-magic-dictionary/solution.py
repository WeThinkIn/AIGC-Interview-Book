class MagicDictionary:
    def __init__(self):
        self.patterns = {}

    def buildDict(self, dictionary):
        table = {}
        for word in dictionary:
            for i, c in enumerate(word):
                mark = word[:i] + "*" + word[i + 1 :]
                table[mark] = table.get(mark, 0) | (1 << (ord(c) - 97))
        self.patterns = table

    def search(self, searchWord):
        for i, c in enumerate(searchWord):
            mask = self.patterns.get(searchWord[:i] + "*" + searchWord[i + 1 :], 0)
            if mask and mask != 1 << (ord(c) - 97):
                return True
        return False
