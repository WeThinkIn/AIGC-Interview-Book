class Solution:
    def evalRPN(self, tokens):
        a = []
        push = a.append
        pop = a.pop
        for item in tokens:
            if item == "+":
                y = pop()
                a[-1] += y
            elif item == "-":
                y = pop()
                a[-1] -= y
            elif item == "*":
                y = pop()
                a[-1] *= y
            elif item == "/":
                y = pop()
                x = a[-1]
                d = abs(x) // abs(y)
                a[-1] = -d if (x < 0) ^ (y < 0) else d
            else:
                push(int(item))
        return a[-1]
