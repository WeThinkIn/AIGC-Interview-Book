from collections import Counter


class Solution:
    def countCharacters(self, words, chars):
        supply = Counter(chars)
        return sum(len(w) for w in words if not Counter(w) - supply)
