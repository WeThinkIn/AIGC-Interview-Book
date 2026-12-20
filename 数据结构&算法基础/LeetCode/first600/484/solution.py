class Solution:
    def findPermutation(self, s):
        out = []
        start = 1
        for i in range(len(s) + 1):
            if i == len(s) or s[i] == "I":
                out.extend(range(i + 1, start - 1, -1))
                start = i + 2
        return out
