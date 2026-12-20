class Solution:
    def restoreString(self, s, indices):
        out = [""] * len(s)
        for ch, i in zip(s, indices):
            out[i] = ch
        return "".join(out)
