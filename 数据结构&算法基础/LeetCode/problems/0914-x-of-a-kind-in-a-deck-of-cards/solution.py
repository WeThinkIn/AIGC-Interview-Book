from collections import Counter
from math import gcd


class Solution:
    def hasGroupsSizeX(self, deck):
        return gcd(*Counter(deck).values()) >= 2
