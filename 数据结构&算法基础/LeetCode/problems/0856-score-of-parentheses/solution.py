class Solution:
    def scoreOfParentheses(self, s):
        level = score = 0
        for i, c in enumerate(s):
            if c == "(":
                level += 1
            else:
                level -= 1
                if s[i - 1] == "(":
                    score += 1 << level
        return score
