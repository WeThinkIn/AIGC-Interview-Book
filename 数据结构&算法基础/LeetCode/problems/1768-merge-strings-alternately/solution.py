from itertools import zip_longest


class Solution:
    def mergeAlternately(self, word1, word2):
        return "".join(a + b for a, b in zip_longest(word1, word2, fillvalue=""))
