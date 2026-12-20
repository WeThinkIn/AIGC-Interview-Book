from itertools import accumulate
from operator import xor


class Solution:
    def xorQueries(self, arr, queries):
        prefix = list(accumulate(arr, xor, initial=0))
        return [prefix[r + 1] ^ prefix[l] for l, r in queries]
