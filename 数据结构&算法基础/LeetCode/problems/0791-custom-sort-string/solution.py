from collections import Counter


class Solution:
    def customSortString(self, order, s):
        freq = Counter(s)
        out = [c * freq.pop(c, 0) for c in order]
        out.extend(c * n for c, n in freq.items())
        return "".join(out)
