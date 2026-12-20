from collections import Counter


class Solution:
    def originalDigits(self, s):
        f = Counter(s)
        count = [0] * 10
        for d, c in ((0, "z"), (2, "w"), (4, "u"), (6, "x"), (8, "g")):
            count[d] = f[c]
        count[1] = f["o"] - count[0] - count[2] - count[4]
        count[3] = f["h"] - count[8]
        count[5] = f["f"] - count[4]
        count[7] = f["s"] - count[6]
        count[9] = f["i"] - count[5] - count[6] - count[8]
        return "".join(str(d) * v for d, v in enumerate(count))
