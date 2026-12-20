class Solution:
    def numberOfLines(self, widths, s):
        lines, used = 1, 0
        for c in s:
            w = widths[ord(c) - 97]
            if used + w > 100:
                lines += 1
                used = 0
            used += w
        return [lines, used]
