class Solution:
    def parseTernary(self, expression):
        stack = []
        for c in reversed(expression):
            if stack and stack[-1] == "?":
                stack.pop()
                yes = stack.pop()
                no = stack.pop()
                stack.append(yes if c == "T" else no)
            elif c != ":":
                stack.append(c)
        return stack[-1]
