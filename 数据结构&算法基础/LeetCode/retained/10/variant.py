from functools import cache


class Solution:
    def isMatch(self, s: str, p: str) -> bool:
        @cache
        def match(i, j):
            if j == len(p):
                return i == len(s)
            first = i < len(s) and (p[j] == "." or p[j] == s[i])
            if j + 1 < len(p) and p[j + 1] == "*":
                return match(i, j + 2) or (first and match(i + 1, j))
            return first and match(i + 1, j + 1)

        return match(0, 0)
