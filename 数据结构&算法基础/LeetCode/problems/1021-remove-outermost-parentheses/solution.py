class Solution:
    def removeOuterParentheses(self, s):
        depth = 0
        ans = []
        for c in s:
            if c == ")":
                depth -= 1
            if depth:
                ans.append(c)
            if c == "(":
                depth += 1
        return "".join(ans)
