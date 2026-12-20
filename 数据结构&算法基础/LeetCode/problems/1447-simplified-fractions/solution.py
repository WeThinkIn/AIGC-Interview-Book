from math import gcd


class Solution:
    def simplifiedFractions(self, n):
        return [
            f"{a}/{b}" for b in range(2, n + 1) for a in range(1, b) if gcd(a, b) == 1
        ]
