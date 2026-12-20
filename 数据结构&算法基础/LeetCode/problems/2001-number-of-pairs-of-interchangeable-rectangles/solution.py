from math import gcd
from collections import defaultdict


class Solution:
    def interchangeableRectangles(self, rectangles):
        seen = defaultdict(int)
        ans = 0
        for w, h in rectangles:
            g = gcd(w, h)
            ratio = w // g, h // g
            ans += seen[ratio]
            seen[ratio] += 1
        return ans
