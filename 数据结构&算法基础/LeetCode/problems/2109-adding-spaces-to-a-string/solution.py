class Solution:
    def addSpaces(self, s, spaces):
        parts = []
        prev = 0
        for i in spaces:
            parts.append(s[prev:i])
            prev = i
        parts.append(s[prev:])
        return " ".join(parts)
