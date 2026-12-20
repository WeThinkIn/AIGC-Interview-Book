from itertools import product


class Solution:
    def letterCasePermutation(self, s):
        choices = [(c, c.swapcase()) if c.isalpha() else (c,) for c in s]
        return ["".join(parts) for parts in product(*choices)]
