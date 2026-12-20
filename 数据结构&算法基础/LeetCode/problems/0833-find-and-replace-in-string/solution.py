class Solution:
    def findReplaceString(self, s, indices, sources, targets):
        parts = []
        cursor = 0
        for i, old, new in sorted(zip(indices, sources, targets)):
            if s.startswith(old, i):
                parts.append(s[cursor:i])
                parts.append(new)
                cursor = i + len(old)
        parts.append(s[cursor:])
        return "".join(parts)
