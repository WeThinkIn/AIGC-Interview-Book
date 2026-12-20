class Solution:
    def truncateSentence(self, s, k):
        pos = -1
        for _ in range(k):
            pos = s.find(" ", pos + 1)
            if pos < 0:
                return s
        return s[:pos]
