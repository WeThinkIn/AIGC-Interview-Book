class Solution:
    def findSubstringInWraproundString(self, s):
        best = [0] * 26
        prev = -2
        length = 0
        for c in s:
            x = ord(c) - 97
            length = length + 1 if x == prev + 1 or (prev == 25 and x == 0) else 1
            if length > best[x]:
                best[x] = length
            prev = x
        return sum(best)
