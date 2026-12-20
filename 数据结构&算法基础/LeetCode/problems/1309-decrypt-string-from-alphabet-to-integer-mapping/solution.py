class Solution:
    def freqAlphabets(self, s):
        i = len(s)
        out = []
        while i:
            if s[i - 1] == "#":
                x = int(s[i - 3 : i - 1])
                i -= 3
            else:
                i -= 1
                x = int(s[i])
            out.append(chr(96 + x))
        return "".join(reversed(out))
