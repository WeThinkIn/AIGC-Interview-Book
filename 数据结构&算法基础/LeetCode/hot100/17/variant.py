from itertools import product


class Solution:
    def letterCombinations(self, digits: str):
        if not digits:
            return []
        keys = ("", "", "abc", "def", "ghi", "jkl", "mno", "pqrs", "tuv", "wxyz")
        groups = [keys[ord(ch) - 48] for ch in digits]
        return list(map("".join, product(*groups)))
