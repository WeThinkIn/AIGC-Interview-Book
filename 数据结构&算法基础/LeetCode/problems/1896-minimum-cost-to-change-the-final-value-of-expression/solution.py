class Solution:
    def minOperationsToFlip(self, expression):
        stack = []
        left = op = None
        for c in expression:
            if c == "(":
                stack.append((left, op))
                left = op = None
                continue
            if c in "&|":
                op = c
                continue
            if c == ")":
                right = left
                left, op = stack.pop()
            else:
                right = (0, 1) if c == "0" else (1, 0)
            if op is None:
                left = right
            else:
                a, b = left
                x, y = right
                left = (
                    min(min(a, x) + (op == "|"), a + x + (op == "&")),
                    min(b + y + (op == "|"), min(b, y) + (op == "&")),
                )
                op = None
        return max(left)
