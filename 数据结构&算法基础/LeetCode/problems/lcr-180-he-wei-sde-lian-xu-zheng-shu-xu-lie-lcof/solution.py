from math import isqrt


class Solution:
    def fileCombination(self, target):
        out = []
        for length in range((isqrt(8 * target + 1) - 1) // 2, 1, -1):
            start, r = divmod(2 * target - length * (length - 1), 2 * length)
            if not r:
                out.append(list(range(start, start + length)))
        return out
