class Solution:
    def isValid(self, s: str) -> bool:
        pairs = {')': '(', ']': '[', '}': '{'}
        stack = []
        for char in s:
            opening = pairs.get(char)
            if opening is None:
                stack.append(char)
            elif not stack or stack.pop() != opening:
                return False
        return not stack
