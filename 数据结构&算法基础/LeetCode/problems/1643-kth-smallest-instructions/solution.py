from math import comb


class Solution:
    def kthSmallestPath(self, destination, k):
        v, h = destination
        out = []
        while v and h:
            count = comb(v + h - 1, v)
            if k <= count:
                out.append("H")
                h -= 1
            else:
                out.append("V")
                v -= 1
                k -= count
        return "".join(out) + "H" * h + "V" * v
