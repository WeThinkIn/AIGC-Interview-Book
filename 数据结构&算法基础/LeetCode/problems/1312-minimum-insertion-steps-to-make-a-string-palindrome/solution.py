class Solution:
    def minInsertions(self, s):
        masks = {}
        for i, c in enumerate(reversed(s)):
            masks[c] = masks.get(c, 0) | 1 << i
        row = 0
        for c in s:
            x = row | masks[c]
            row = x & ~(x - ((row << 1) | 1))
        return len(s) - row.bit_count()
