from collections import defaultdict


class WordDistance:
    def __init__(self, wordsDict):
        self.pos = defaultdict(list)
        for i, w in enumerate(wordsDict):
            self.pos[w].append(i)

    def shortest(self, word1, word2):
        a, b = self.pos[word1], self.pos[word2]
        i = j = 0
        best = abs(a[0] - b[0])
        while i < len(a) and j < len(b):
            diff = a[i] - b[j]
            best = min(best, abs(diff))
            if best == 1:
                break
            if diff < 0:
                i += 1
            else:
                j += 1
        return best
