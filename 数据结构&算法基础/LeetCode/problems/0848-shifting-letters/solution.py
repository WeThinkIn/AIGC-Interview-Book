class Solution:
    def shiftingLetters(self, s, shifts):
        out = list(s)
        offset = 0
        for i in range(len(s) - 1, -1, -1):
            offset = (offset + shifts[i]) % 26
            out[i] = chr(97 + (ord(s[i]) - 97 + offset) % 26)
        return "".join(out)
