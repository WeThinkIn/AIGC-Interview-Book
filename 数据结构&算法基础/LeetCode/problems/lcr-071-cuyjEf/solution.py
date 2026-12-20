from itertools import accumulate
from random import randrange
from bisect import bisect_right


class Solution:
    def __init__(self, w):
        self.ends = list(accumulate(w))

    def pickIndex(self):
        return bisect_right(self.ends, randrange(self.ends[-1]))
