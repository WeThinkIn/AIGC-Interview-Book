class WordFilter:
    def __init__(self, words):
        self.lookup = {}
        seen = set()
        for i in range(len(words) - 1, -1, -1):
            w = words[i]
            if w in seen:
                continue
            seen.add(w)
            for j in range(1, len(w) + 1):
                prefix = w[:j]
                for k in range(len(w)):
                    self.lookup.setdefault((prefix, w[k:]), i)

    def f(self, pref, suff):
        return self.lookup.get((pref, suff), -1)
