from math import comb


class Solution:
    def countVowelStrings(self, n):
        return comb(n + 4, 4)
