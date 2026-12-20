class Solution:
    def parseBoolExpr(self, expression):
        stack = []
        for c in expression:
            if c in "(,":
                continue
            if c != ")":
                stack.append(c)
                continue
            yes = no = False
            while stack[-1] in "tf":
                v = stack.pop()
                if v == "t":
                    yes = True
                else:
                    no = True
            op = stack.pop()
            result = not yes if op == "!" else yes if op == "|" else not no
            stack.append("t" if result else "f")
        return stack[0] == "t"
