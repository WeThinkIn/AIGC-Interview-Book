from functools import cache


class Solution:
    def rotatedDigits(self, n):
        digits = list(map(int, str(n)))

        @cache
        def count(i, limited, changed):
            if i == len(digits):
                return int(changed)
            top = digits[i] if limited else 9
            return sum(
                count(i + 1, limited and d == top, changed or d in (2, 5, 6, 9))
                for d in (0, 1, 2, 5, 6, 8, 9)
                if d <= top
            )

        return count(0, True, False)
