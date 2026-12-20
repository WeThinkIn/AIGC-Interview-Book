class Solution:
    def areSentencesSimilar(self, sentence1, sentence2):
        a, b = sentence1.split(), sentence2.split()
        if len(a) > len(b):
            a, b = b, a
        i = 0
        while i < len(a) and a[i] == b[i]:
            i += 1
        j = 0
        while j < len(a) - i and a[-1 - j] == b[-1 - j]:
            j += 1
        return i + j == len(a)
