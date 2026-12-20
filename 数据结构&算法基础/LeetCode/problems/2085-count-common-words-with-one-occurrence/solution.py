from collections import Counter


class Solution:
    def countWords(self, words1, words2):
        a, b = Counter(words1), Counter(words2)
        return sum(v == 1 and b.get(x) == 1 for x, v in a.items())
