class Solution:
    def spellchecker(self, wordlist, queries):
        exact = set(wordlist)
        lower = {}
        vowels = {}
        table = str.maketrans("aeiou", "*****")
        for w in wordlist:
            key = w.lower()
            lower.setdefault(key, w)
            vowels.setdefault(key.translate(table), w)
        out = []
        for q in queries:
            if q in exact:
                out.append(q)
            else:
                key = q.lower()
                out.append(
                    lower[key] if key in lower else vowels.get(key.translate(table), "")
                )
        return out
