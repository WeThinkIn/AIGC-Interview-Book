from collections import Counter
from math import comb


class Solution:
    def numTilePossibilities(self, tiles):
        dp = [1]
        for total in Counter(tiles).values():
            nxt = [0] * (len(dp) + total)
            for n, cnt in enumerate(dp):
                for k in range(total + 1):
                    nxt[n + k] += cnt * comb(n + k, k)
            dp = nxt
        return sum(dp) - 1
