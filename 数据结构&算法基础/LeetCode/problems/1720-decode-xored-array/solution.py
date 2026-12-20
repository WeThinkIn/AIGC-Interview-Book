from itertools import accumulate
from operator import xor


class Solution:
    def decode(self, encoded, first):
        return list(accumulate(encoded, xor, initial=first))
