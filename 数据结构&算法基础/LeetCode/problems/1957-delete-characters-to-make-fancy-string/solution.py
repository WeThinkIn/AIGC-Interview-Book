class Solution:
    def makeFancyString(self, s):
        out = []
        for ch in s:
            if len(out) < 2 or not (out[-1] == out[-2] == ch):
                out.append(ch)
        return "".join(out)
