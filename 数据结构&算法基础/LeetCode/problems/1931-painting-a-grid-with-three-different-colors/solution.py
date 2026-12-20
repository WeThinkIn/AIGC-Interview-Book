from itertools import product


class Solution:
    def colorTheGrid(self, m, n):
        states = [
            p
            for p in product(range(3), repeat=m)
            if all(x != y for x, y in zip(p, p[1:]))
        ]
        ok = [
            [j for j, q in enumerate(states) if all(x != y for x, y in zip(p, q))]
            for p in states
        ]
        dp = [1] * len(states)
        for _ in range(n - 1):
            dp = [sum(dp[j] for j in row) % 1000000007 for row in ok]
        return sum(dp) % 1000000007
