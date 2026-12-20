from functools import cache


class Solution:
    def diffWaysToCompute(self, expression):
        @cache
        def solve(left, right):
            out = []
            for i in range(left, right):
                op = expression[i]
                if op.isdigit():
                    continue
                for a in solve(left, i):
                    for b in solve(i + 1, right):
                        out.append(
                            a + b if op == "+" else a - b if op == "-" else a * b
                        )
            return out or [int(expression[left:right])]

        return solve(0, len(expression))
