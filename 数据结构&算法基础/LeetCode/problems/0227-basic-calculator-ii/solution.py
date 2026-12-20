class Solution:
    def calculate(self, s):
        total = term = num = 0
        op = "+"
        for i, ch in enumerate(s):
            if ch.isdigit():
                num = num * 10 + ord(ch) - 48
            if ch in "+-*/" or i == len(s) - 1:
                if op == "+":
                    total += term
                    term = num
                elif op == "-":
                    total += term
                    term = -num
                elif op == "*":
                    term *= num
                else:
                    term = term // num if term >= 0 else -((-term) // num)
                op = ch
                num = 0
        return total + term
