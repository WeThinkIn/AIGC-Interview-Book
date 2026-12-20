from math import gcd


class Solution:
    def fractionAddition(self, expression):
        total = 0
        for term in expression.replace("-", "+-").split("+"):
            if term:
                a, b = term.split("/")
                total += int(a) * (2520 // int(b))
        d = gcd(total, 2520)
        return f"{total // d}/{2520 // d}"
