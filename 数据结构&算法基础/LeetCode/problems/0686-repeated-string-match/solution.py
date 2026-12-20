class Solution:
    def repeatedStringMatch(self, a, b):
        k = (len(b) + len(a) - 1) // len(a)
        text = a * k
        if b in text:
            return k
        return k + 1 if b in text + a else -1
