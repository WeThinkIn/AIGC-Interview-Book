from collections import Counter
from itertools import chain


class Solution:
    def mergeSimilarItems(self, items1, items2):
        weights = Counter()
        for x, w in chain(items1, items2):
            weights[x] += w
        return [[x, weights[x]] for x in sorted(weights)]
