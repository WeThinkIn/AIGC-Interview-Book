from functools import lru_cache


class Solution:
    def canIWin(self, maxChoosableInteger, desiredTotal):
        n = maxChoosableInteger
        if desiredTotal <= n:
            return True
        if n * (n + 1) // 2 < desiredTotal:
            return False

        @lru_cache(None)
        def win(mask, rest):
            for v in range(n, 0, -1):
                bit = 1 << (v - 1)
                if mask & bit:
                    continue
                if v >= rest or not win(mask | bit, rest - v):
                    return True
            return False

        return win(0, desiredTotal)
