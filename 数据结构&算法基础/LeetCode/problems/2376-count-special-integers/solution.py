from math import perm


class Solution:
    def countSpecialNumbers(self, n):
        digits = list(map(int, str(n)))
        m = len(digits)
        ans = sum(9 * perm(9, k - 1) for k in range(1, m))
        used = 0
        for i, x in enumerate(digits):
            lower = (1 << x) - 1
            choices = x - (used & lower).bit_count() - (i == 0)
            ans += choices * perm(9 - i, m - i - 1)
            if used >> x & 1:
                return ans
            used |= 1 << x
        return ans + 1
