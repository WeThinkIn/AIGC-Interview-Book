from itertools import groupby


class Solution:
    def expressiveWords(self, s, words):
        def groups(w):
            return [(c, sum(1 for _ in g)) for c, g in groupby(w)]

        target = groups(s)
        count = 0
        for w in words:
            parts = groups(w)
            if len(parts) == len(target) and all(
                c == d and (a == b or a >= 3 and a > b)
                for (c, a), (d, b) in zip(target, parts)
            ):
                count += 1
        return count
