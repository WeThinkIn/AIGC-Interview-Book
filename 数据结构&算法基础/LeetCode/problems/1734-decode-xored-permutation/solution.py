from itertools import accumulate
from operator import xor


class Solution:
    def decode(self, encoded):
        n = len(encoded) + 1
        first = 0 if n % 4 == 3 else 1
        for i in range(1, n - 1, 2):
            first ^= encoded[i]
        return list(accumulate(encoded, xor, initial=first))
