from functools import lru_cache


class Solution:
    def minDays(self, n):
        @lru_cache(None)
        def days(x):
            if x < 2:
                return x
            return 1 + min(x % 2 + days(x // 2), x % 3 + days(x // 3))

        return days(n)
