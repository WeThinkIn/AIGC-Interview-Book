from itertools import chain, zip_longest


class Solution:
    def arrayStringsAreEqual(self, word1, word2):
        return all(
            x == y
            for x, y in zip_longest(
                chain.from_iterable(word1), chain.from_iterable(word2)
            )
        )
