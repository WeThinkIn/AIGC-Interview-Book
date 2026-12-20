from collections import Counter


class Solution:
    def countOfAtoms(self, formula):
        counts = Counter()
        scale = 1
        saved = []
        number = 0
        power = 1
        i = len(formula) - 1
        while i >= 0:
            c = formula[i]
            if c.isdigit():
                number += int(c) * power
                power *= 10
            else:
                if c == ")":
                    saved.append(scale)
                    scale *= number or 1
                elif c == "(":
                    scale = saved.pop()
                else:
                    end = i + 1
                    while formula[i].islower():
                        i -= 1
                    counts[formula[i:end]] += scale * (number or 1)
                number = 0
                power = 1
            i -= 1
        return "".join(
            x + (str(counts[x]) if counts[x] > 1 else "") for x in sorted(counts)
        )
