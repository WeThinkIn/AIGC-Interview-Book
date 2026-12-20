from math import gcd


class Solution:
    def findLexSmallestString(self, s, a, b):
        n = len(s)
        step = gcd(a, 10)
        turn = gcd(n, b)
        best = s
        for shift in range(0, n, turn):
            row = s[shift:] + s[:shift]
            even = (-int(row[0])) % 10 if b % 2 else 0
            odd = (-int(row[1])) % 10
            even = (even + step - 1) // step * step
            odd = (odd + step - 1) // step * step
            trial = "".join(
                str((int(x) + (odd if i % 2 else even)) % 10) for i, x in enumerate(row)
            )
            if trial < best:
                best = trial
        return best
