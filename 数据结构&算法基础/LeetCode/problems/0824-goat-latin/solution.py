class Solution:
    def toGoatLatin(self, sentence):
        out = []
        for i, w in enumerate(sentence.split(), 1):
            if w[0] not in "aeiouAEIOU":
                w = w[1:] + w[0]
            out.append(w + "ma" + "a" * i)
        return " ".join(out)
