class Solution:
    def reverseByType(self, s):
        letters = []
        others = []
        for c in s:
            (letters if c.isalpha() else others).append(c)
        return "".join(letters.pop() if c.isalpha() else others.pop() for c in s)
