class Solution:
    def solveEquation(self, equation):
        def parse(side):
            a = b = 0
            for item in side.replace("-", "+-").split("+"):
                if not item:
                    continue
                if item[-1] == "x":
                    t = item[:-1]
                    a += 1 if not t else -1 if t == "-" else int(t)
                else:
                    b += int(item)
            return a, b

        l, r = equation.split("=")
        a, b = parse(l)
        c, d = parse(r)
        if a == c:
            return "Infinite solutions" if b == d else "No solution"
        return "x=" + str((d - b) // (a - c))
