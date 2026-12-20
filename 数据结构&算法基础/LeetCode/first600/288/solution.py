class ValidWordAbbr:
    def _abbr(self, s):
        return s if len(s) <= 2 else (s[0], len(s), s[-1])

    def __init__(self, dictionary):
        self.val = {}
        for w in dictionary:
            k = self._abbr(w)
            if self.val.setdefault(k, w) != w:
                self.val[k] = None

    def isUnique(self, word):
        return self.val.get(self._abbr(word), word) == word
