from itertools import zip_longest


class Solution:
    def printVertically(self, s):
        return ["".join(row).rstrip() for row in zip_longest(*s.split(), fillvalue=" ")]
