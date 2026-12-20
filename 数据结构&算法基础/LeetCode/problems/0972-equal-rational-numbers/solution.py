from fractions import Fraction


class Solution:
    def isRationalEqual(self, s, t):
        def parse(text):
            whole, _, decimal = text.partition(".")
            fixed, _, cycle = decimal.partition("(")
            num = Fraction(int(whole + fixed), 10 ** len(fixed))
            if cycle:
                part = cycle[:-1]
                num += Fraction(int(part), (10 ** len(part) - 1) * 10 ** len(fixed))
            return num

        return parse(s) == parse(t)
