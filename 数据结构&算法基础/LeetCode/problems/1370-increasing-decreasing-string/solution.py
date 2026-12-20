from collections import Counter


class Solution:
    def sortString(self, s):
        freq = Counter(s)
        chars = sorted(freq)
        out = []
        while len(out) < len(s):
            for c in chars:
                if freq[c]:
                    freq[c] -= 1
                    out.append(c)
            chars.reverse()
        return "".join(out)
