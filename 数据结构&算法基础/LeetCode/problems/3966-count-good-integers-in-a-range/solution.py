from functools import cache


class Solution:
    def goodIntegers(self, l, r, k):
        def count(limit):
            digits = list(map(int, str(limit)))

            @cache
            def solve(i, prev, tight):
                if i == len(digits):
                    return 1
                top = digits[i] if tight else 9
                total = 0
                for d in range(top + 1):
                    if prev != -1 and abs(prev - d) > k:
                        continue
                    last = -1 if prev == -1 and d == 0 else d
                    total += solve(i + 1, last, tight and d == top)
                return total

            return solve(0, -1, True)

        return count(r) - count(l - 1)
