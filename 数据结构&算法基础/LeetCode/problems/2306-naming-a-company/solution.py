from collections import defaultdict
from itertools import combinations


class Solution:
    def distinctNames(self, ideas):
        groups = defaultdict(set)
        for word in ideas:
            groups[word[0]].add(word[1:])
        total = 0
        for a, b in combinations(groups.values(), 2):
            shared = len(a & b)
            total += (len(a) - shared) * (len(b) - shared)
        return total * 2
