from itertools import chain


class Solution:
    def placeWordInCrossword(self, board, word):
        rev = word[::-1]

        def ok(slot, target):
            return all(x == " " or x == y for x, y in zip(slot, target))

        for row in chain(board, zip(*board)):
            for slot in "".join(row).split("#"):
                if len(slot) == len(word) and (ok(slot, word) or ok(slot, rev)):
                    return True
        return False
