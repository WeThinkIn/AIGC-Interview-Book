class Solution:
    def calculate(self, s):
        total = value = 0
        sign = 1
        outer = [1]
        for ch in s:
            if ch.isdigit():
                value = value * 10 + ord(ch) - 48
            elif ch in "+-":
                total += sign * value
                value = 0
                sign = outer[-1] if ch == "+" else -outer[-1]
            elif ch == "(":
                outer.append(sign)
            elif ch == ")":
                total += sign * value
                value = 0
                outer.pop()
        return total + sign * value
