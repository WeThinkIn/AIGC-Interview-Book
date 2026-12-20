class Solution:
    def partitionString(self, s):
        seen = set()
        parts = 1
        for c in s:
            if c in seen:
                parts += 1
                seen.clear()
            seen.add(c)
        return parts
