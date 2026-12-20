from itertools import zip_longest


class Solution:
    def backspaceCompare(self, s, t):
        def letters(w):
            skip = 0
            for c in reversed(w):
                if c == "#":
                    skip += 1
                elif skip:
                    skip -= 1
                else:
                    yield c

        return all(a == b for a, b in zip_longest(letters(s), letters(t)))
