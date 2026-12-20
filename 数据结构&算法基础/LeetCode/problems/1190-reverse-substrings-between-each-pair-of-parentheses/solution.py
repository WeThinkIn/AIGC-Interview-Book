class Solution:
    def reverseParentheses(self, s):
        pair = {}
        stack = []
        for i, c in enumerate(s):
            if c == "(":
                stack.append(i)
            elif c == ")":
                j = stack.pop()
                pair[i] = j
                pair[j] = i
        i = 0
        step = 1
        ans = []
        while 0 <= i < len(s):
            if s[i] in "()":
                i = pair[i]
                step = -step
            else:
                ans.append(s[i])
            i += step
        return "".join(ans)
