from functools import lru_cache


class Solution:
    def scoreOfStudents(self, s, answers):
        values = list(map(int, s[::2]))
        ops = s[1::2]
        correct = 0
        term = values[0]
        for op, x in zip(ops, values[1:]):
            if op == "*":
                term *= x
            else:
                correct += term
                term = x
        correct += term

        @lru_cache(None)
        def results(l, r):
            if l == r:
                return {values[l]}
            out = set()
            for j in range(l, r):
                right = results(j + 1, r)
                mul = ops[j] == "*"
                for x in results(l, j):
                    for y in right:
                        v = x * y if mul else x + y
                        out.add(v if v <= 1000 else 1001)
            return out

        possible = results(0, len(values) - 1)
        return sum(5 if x == correct else 2 if x in possible else 0 for x in answers)
