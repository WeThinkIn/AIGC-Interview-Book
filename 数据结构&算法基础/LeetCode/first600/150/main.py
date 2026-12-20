class Solution:
    def evalRPN(self, tokens):
        stack = []
        for x in tokens:
            if x not in {"+", "-", "*", "/"}:
                stack.append(int(x))
                continue
            b = stack.pop()
            a = stack.pop()
            if x == "+":
                v = a + b
            elif x == "-":
                v = a - b
            elif x == "*":
                v = a * b
            else:
                v = abs(a) // abs(b)
                if (a < 0) != (b < 0):
                    v = -v
            stack.append(v)
        return stack[0]
