class Solution:
    def validateStackSequences(self, putIn, takeOut):
        stack = []
        j = 0
        for value in putIn:
            stack.append(value)
            while stack and j < len(takeOut) and stack[-1] == takeOut[j]:
                stack.pop()
                j += 1
        return j == len(takeOut) and not stack
