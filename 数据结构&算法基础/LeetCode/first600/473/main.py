from functools import lru_cache


class Solution:
    def makesquare(self, matchsticks):
        total = sum(matchsticks)
        if total % 4:
            return False
        target = total // 4
        sticks = sorted(matchsticks, reverse=True)
        if sticks[0] > target:
            return False
        n = len(sticks)

        @lru_cache(None)
        def fill(mask, rest):
            if mask == (1 << n) - 1:
                return True
            previous = 0
            for i, x in enumerate(sticks):
                bit = 1 << i
                if mask & bit or x > rest or x == previous:
                    continue
                if fill(mask | bit, rest - x if rest > x else target):
                    return True
                previous = x
                if rest == target:
                    break
            return False

        return fill(0, target)
