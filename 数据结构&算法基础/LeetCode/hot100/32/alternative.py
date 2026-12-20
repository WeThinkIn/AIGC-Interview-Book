class Solution:
    def longestValidParentheses(self, s):
        unmatched = [-1]
        best = 0
        for i, c in enumerate(s):
            if c == "(":
                unmatched.append(i)
            elif len(unmatched) == 1:
                unmatched[0] = i
            else:
                unmatched.pop()
                length = i - unmatched[-1]
                if length > best:
                    best = length
        return best
