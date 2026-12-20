from functools import lru_cache


class Solution:
    def earliestAndLatest(self, n, firstPlayer, secondPlayer):
        @lru_cache(None)
        def play(size, a, b):
            if a + b == size + 1:
                return 1, 1
            if a + b > size + 1:
                return play(size, size + 1 - b, size + 1 - a)
            ranks = {(1, 1)}
            for i in range(1, (size + 1) // 2 + 1):
                j = size + 1 - i
                choices = (a,) if a in (i, j) else (b,) if b in (i, j) else (i, j)
                increments = {(x < a, x < b) for x in choices}
                ranks = {(u + du, v + dv) for u, v in ranks for du, dv in increments}
            rounds = [play((size + 1) // 2, u, v) for u, v in ranks]
            return 1 + min(x for x, _ in rounds), 1 + max(y for _, y in rounds)

        return list(play(n, firstPlayer, secondPlayer))
