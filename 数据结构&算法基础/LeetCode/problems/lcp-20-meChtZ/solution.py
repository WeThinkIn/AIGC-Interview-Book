from functools import cache


class Solution:
    def busRapidTransit(
        self, target: int, inc: int, dec: int, jump: list[int], cost: list[int]
    ) -> int:
        buses = list(zip(jump, cost))

        @cache
        def travel(x):
            if x <= 1:
                return x * inc
            best = x * inc
            for scale, fee in buses:
                q, r = divmod(x, scale)
                if q:
                    best = min(best, travel(q) + fee + r * inc)
                if r:
                    best = min(best, travel(q + 1) + fee + (scale - r) * dec)
            return best

        return travel(target) % 1000000007
