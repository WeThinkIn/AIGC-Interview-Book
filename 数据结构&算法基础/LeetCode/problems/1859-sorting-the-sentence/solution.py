class Solution:
    def sortSentence(self, s):
        parts = s.split()
        out = [""] * len(parts)
        for w in parts:
            out[int(w[-1]) - 1] = w[:-1]
        return " ".join(out)
