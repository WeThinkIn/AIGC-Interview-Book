class Solution:
    def makeGood(self, s):
        stack = []
        for c in s:
            if stack and ord(stack[-1]) ^ ord(c) == 32:
                stack.pop()
            else:
                stack.append(c)
        return "".join(stack)
