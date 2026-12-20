import re
from collections import defaultdict


class Solution:
    def basicCalculatorIV(self, expression, evalvars, evalints):
        values = dict(zip(evalvars, evalints))
        tokens = re.findall(r"[a-z]+|[0-9]+|[()+*-]", expression)
        i = 0

        def factor():
            nonlocal i
            token = tokens[i]
            i += 1
            if token == "(":
                result = poly()
                i += 1
                return result
            if token.isdigit():
                return {(): int(token)}
            if token in values:
                return {(): values[token]}
            return {(token,): 1}

        def product():
            nonlocal i
            result = factor()
            while i < len(tokens) and tokens[i] == "*":
                i += 1
                term = factor()
                new = defaultdict(int)
                for a, x in result.items():
                    for b, y in term.items():
                        new[tuple(sorted(a + b))] += x * y
                result = {m: c for m, c in new.items() if c}
            return result

        def poly():
            nonlocal i
            result = product()
            while i < len(tokens) and tokens[i] in ("+", "-"):
                sign = 1 if tokens[i] == "+" else -1
                i += 1
                for m, c in product().items():
                    result[m] = result.get(m, 0) + sign * c
                    if not result[m]:
                        del result[m]
            return result

        terms = poly()
        return [
            "*".join((str(terms[m]),) + m)
            for m in sorted(terms, key=lambda m: (-len(m), m))
            if terms[m]
        ]
