from fractions import Fraction
from functools import cache


class Solution:
    def judgePoint24(self, cards):
        @cache
        def possible(state):
            if len(state) == 1:
                return state[0] == 24
            for i, a in enumerate(state):
                for j in range(i):
                    b = state[j]
                    rest = state[:j] + state[j + 1 : i] + state[i + 1 :]
                    options = {a + b, a - b, b - a, a * b}
                    if b:
                        options.add(a / b)
                    if a:
                        options.add(b / a)
                    for x in options:
                        if possible(tuple(sorted(rest + (x,)))):
                            return True
            return False

        return possible(tuple(sorted(map(Fraction, cards))))
