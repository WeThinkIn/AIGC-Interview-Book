from collections import Counter


class Solution:
    def isItPossible(self, word1, word2):
        a, b = Counter(word1), Counter(word2)
        if abs(len(a) - len(b)) > 2:
            return False
        for x, cx in a.items():
            for y, cy in b.items():
                if x == y:
                    if len(a) == len(b):
                        return True
                elif len(a) - (cx == 1) + (y not in a) == len(b) - (cy == 1) + (
                    x not in b
                ):
                    return True
        return False
