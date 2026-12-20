from math import comb


class Solution:
    def numberOfWays(self, startPos, endPos, k):
        delta = abs(endPos - startPos)
        if delta > k or (k - delta) % 2:
            return 0
        return comb(k, (k - delta) // 2) % 1000000007
