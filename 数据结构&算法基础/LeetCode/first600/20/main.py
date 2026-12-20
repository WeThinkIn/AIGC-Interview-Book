class Solution:
    def isValid(self, s: str) -> bool:
        if len(s) & 1:
            return False
        closing = {'(': ')', '[': ']', '{': '}'}
        expected = []
        for char in s:
            if char in closing:
                expected.append(closing[char])
            elif not expected or expected.pop() != char:
                return False
        return not expected
