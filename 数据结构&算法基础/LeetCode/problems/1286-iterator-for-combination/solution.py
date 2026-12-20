class CombinationIterator:
    def __init__(self, characters, combinationLength):
        self.s = characters
        self.pos = list(range(combinationLength))
        self.valid = True

    def next(self):
        a = self.pos
        out = "".join(self.s[i] for i in a)
        offset = len(self.s) - len(a)
        i = len(a) - 1
        while i >= 0 and a[i] == offset + i:
            i -= 1
        if i < 0:
            self.valid = False
        else:
            a[i] += 1
            for j in range(i + 1, len(a)):
                a[j] = a[j - 1] + 1
        return out

    def hasNext(self):
        return self.valid
