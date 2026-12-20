from collections import Counter


class Solution:
    def mostPopularCreator(self, creators, ids, views):
        total = Counter()
        best = {}
        for c, name, v in zip(creators, ids, views):
            total[c] += v
            key = (-v, name)
            if c not in best or key < best[c]:
                best[c] = key
        peak = max(total.values())
        return [[c, best[c][1]] for c in total if total[c] == peak]
