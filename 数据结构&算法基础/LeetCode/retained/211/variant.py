class WordDictionary:
    def __init__(self):
        self.buckets = {}

    def addWord(self, word):
        n = len(word)
        if n not in self.buckets:
            self.buckets[n] = [0, [{} for _ in word]]
        group = self.buckets[n]
        bit = 1 << group[0]
        group[0] += 1
        for table, ch in zip(group[1], word):
            table[ch] = table.get(ch, 0) | bit

    def search(self, word):
        group = self.buckets.get(len(word))
        if group is None:
            return False
        mask = -1
        for table, ch in zip(group[1], word):
            if ch == ".":
                continue
            mask &= table.get(ch, 0)
            if not mask:
                return False
        return True
