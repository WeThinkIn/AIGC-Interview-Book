import re


class Solution:
    def calculate(self, s):
        terms = []
        op = "+"
        for token in re.findall(r"[0-9]+|[-+*/]", s):
            if token in ("+", "-", "*", "/"):
                op = token
                continue
            value = int(token)
            if op == "+":
                terms.append(value)
            elif op == "-":
                terms.append(-value)
            elif op == "*":
                terms[-1] *= value
            else:
                x = terms[-1]
                terms[-1] = x // value if x >= 0 else -((-x) // value)
        return sum(terms)
