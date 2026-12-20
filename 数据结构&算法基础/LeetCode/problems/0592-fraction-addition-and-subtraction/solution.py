import re
from math import gcd


class Solution:
    def fractionAddition(self, expression):
        a, b = 0, 1
        for top, bottom in re.findall(r"([+-]?[0-9]+)/([0-9]+)", expression):
            c, d = int(top), int(bottom)
            a, b = a * d + c * b, b * d
            g = gcd(a, b)
            a //= g
            b //= g
        return f"{a}/{b}"
