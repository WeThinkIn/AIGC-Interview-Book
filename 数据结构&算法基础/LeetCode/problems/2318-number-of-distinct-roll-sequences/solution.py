from math import gcd


class Solution:
    def distinctSequences(self, n):
        if n == 1:
            return 6
        pairs = [
            (i, j)
            for i in range(1, 7)
            for j in range(1, 7)
            if i != j and gcd(i, j) == 1
        ]
        before = [
            [p for p, (a, b) in enumerate(pairs) if b == x and a != y] for x, y in pairs
        ]
        dp = [1] * len(pairs)
        for _ in range(2, n):
            dp = [sum(dp[j] for j in indices) % 1000000007 for indices in before]
        return sum(dp) % 1000000007
