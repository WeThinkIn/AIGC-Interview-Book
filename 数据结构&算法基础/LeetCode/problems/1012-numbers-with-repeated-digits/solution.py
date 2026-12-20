from math import perm


class Solution:
    def numDupDigitsAtMostN(self, n):
        s = str(n)
        d = len(s)
        unique = sum(9 * perm(9, i - 1) for i in range(1, d))
        used = set()
        for i, c in enumerate(s):
            x = int(c)
            smaller = sum(k not in used for k in range(int(i == 0), x))
            unique += smaller * perm(9 - i, d - i - 1)
            if x in used:
                break
            used.add(x)
        else:
            unique += 1
        return n - unique
