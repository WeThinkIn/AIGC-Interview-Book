import re


class Solution:
    def strongPasswordChecker(self, password):
        n = len(password)
        absent = sum(
            re.search(p, password) is None for p in ("[a-z]", "[A-Z]", "[0-9]")
        )
        if n < 6:
            return max(6 - n, absent)
        replace = one = two = 0
        for match in re.finditer(r"(.)\1{2,}", password):
            length = match.end() - match.start()
            replace += length // 3
            one += length % 3 == 0
            two += length % 3 == 1
        extra = max(0, n - 20)
        use = min(extra, one)
        rest = extra - use
        twice = min(two, rest // 2)
        replace -= use + twice + (rest - 2 * twice) // 3
        return extra + max(absent, replace)
