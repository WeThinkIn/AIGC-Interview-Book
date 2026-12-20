class Solution:
    def isOneEditDistance(self, s, t):
        if len(s) > len(t):
            s, t = t, s
        if len(t) - len(s) > 1:
            return False
        i = 0
        while i < len(s) and s[i] == t[i]:
            i += 1
        if i == len(s):
            return len(t) > len(s)
        j = i + (len(s) == len(t))
        k = i + 1
        while j < len(s) and s[j] == t[k]:
            j += 1
            k += 1
        return j == len(s)
