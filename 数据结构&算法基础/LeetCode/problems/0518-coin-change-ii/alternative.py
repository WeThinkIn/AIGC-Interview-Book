from math import gcd


class Solution:
    def change(self, amount, coins):
        if not amount:
            return 1
        valid = [v for v in coins if v <= amount]
        if not valid:
            return 0
        g = gcd(*valid)
        if amount % g:
            return 0
        amount //= g
        values = sorted(x // g for x in valid)
        ways = [0] * (amount + 1)
        for x in range(0, amount + 1, values[0]):
            ways[x] = 1
        for v in values[1:]:
            for x in range(v, amount + 1):
                ways[x] += ways[x - v]
        return ways[-1]
