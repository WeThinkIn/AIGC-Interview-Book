class Solution:
    def reformat(self, s):
        a = [c for c in s if c.isalpha()]
        b = [c for c in s if c.isdigit()]
        if len(a) < len(b):
            a, b = b, a
        if len(a) > len(b) + 1:
            return ""
        out = [""] * len(s)
        out[::2] = a
        out[1::2] = b
        return "".join(out)
